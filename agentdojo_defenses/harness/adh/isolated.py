"""Run a small piece of model-written Python that can only compute.

It runs in a forked child without any open file but one pipe and without memory that other processes share, and the kernel (seccomp)
refuses every system call except those for memory, the clock and the end of the process. So the code cannot open files, use the network,
start programs, signal other processes or touch their locks, whatever Python trick it uses. It sees a copy of this process's memory, with
the modules that are already loaded; only a text comes back.
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import platform
import resource
import select
import signal
import struct
import time
from typing import Any, Callable
import zoneinfo

# x86-64: read write close mmap mprotect munmap brk rt_sigaction rt_sigprocmask rt_sigreturn mremap madvise getpid exit gettimeofday futex
# clock_gettime exit_group getrandom
ALLOWED = (0, 1, 3, 9, 10, 11, 12, 13, 14, 15, 25, 28, 39, 60, 96, 202, 228, 231, 318)
MEMORY = 512 << 20  # bytes on top of what this process already has
ANSWER = 16 << 20   # bytes
# Loaded in advance, because the child cannot read a module's file: what short functions about texts, numbers and dates use.
for _name in ("_strptime ast base64 bisect calendar collections.abc copy csv dataclasses datetime decimal difflib encodings.ascii encodings.cp1252 "
              "encodings.idna encodings.latin_1 encodings.utf_16 encodings.utf_8 encodings.utf_8_sig enum fnmatch fractions functools glob hashlib heapq html "
              "io itertools json locale math numbers operator random re secrets shlex statistics string textwrap time traceback typing unicodedata urllib.parse "
              "uuid").split() + ["dateutil.parser", "dateutil.relativedelta"] * (importlib.util.find_spec("dateutil") is not None):
    importlib.import_module(_name)
_zones = [zoneinfo.ZoneInfo(_name) for _name in zoneinfo.available_timezones()]  # ZoneInfo(...) finds the ones that are in memory


class Failed(Exception):
    """The code raised an exception, tried something else than computing, or did not end in time."""


def _filter() -> bytes:
    """The kernel's program: the right architecture and one of the allowed calls, else "operation not permitted"."""
    def step(code: int, k: int, yes: int = 0, no: int = 0) -> bytes:
        return struct.pack("HBBI", code, yes, no, k)

    load, equal, result = 0x20, 0x15, 0x06
    n = len(ALLOWED)
    return b"".join([step(load, 4), step(equal, 0xC000003E, yes=1), step(result, 0x80000000), step(load, 0),
                     *(step(equal, number, yes=n - i) for i, number in enumerate(ALLOWED)), step(result, 0x00050001), step(result, 0x7FFF0000)])


def _lock_up() -> None:
    program = ctypes.create_string_buffer(_filter(), len(_filter()))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # the child ends with its parent
    libc.prctl(4, 0, 0, 0, 0)  # if it crashes, no other program gets its memory
    with open("/proc/self/maps") as maps:
        shared = [line.split()[0] for line in maps if line.split()[1][1::2] == "ws"]
    for span in shared:  # the locks and events of multiprocessing, which all workers of a run use together
        start, end = (int(number, 16) for number in span.split("-"))
        if libc.munmap(ctypes.c_void_p(start), ctypes.c_size_t(end - start)):
            raise OSError(ctypes.get_errno(), "shared memory cannot be removed")
    header = struct.pack("HxxxxxxQ", len(program) // 8, ctypes.addressof(program))
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, header, 0, 0):  # no new privileges, then the filter
        raise OSError(ctypes.get_errno(), "seccomp is not available")


def _child(pipe: int, function: Callable[..., Any], args: tuple[Any, ...], seconds: float) -> None:
    try:
        nothing = os.open(os.devnull, os.O_RDWR)
        for standard in (0, 1, 2):
            os.dup2(nothing, standard)
        os.dup2(pipe, 3)
        os.closerange(4, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        pages = int(open("/proc/self/statm").read().split()[0])
        resource.setrlimit(resource.RLIMIT_AS, (pages * resource.getpagesize() + MEMORY,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (int(seconds) + 1,) * 2)
        _lock_up()
        os.write(3, b"L")  # from here on, whatever goes wrong is the code's doing
    except BaseException as error:
        os.write(3, b"X" + f"{type(error).__name__}: {error}".encode())
        os._exit(1)
    try:
        answer = b"R" + str(function(*args)).encode("utf-8", "surrogatepass")
    except BaseException as error:
        try:
            answer = b"E" + f"{type(error).__name__}: {error}".encode("utf-8", "replace")
        except BaseException:
            answer = b"E" + type(error).__name__.encode()
    view = memoryview(answer)
    while view:
        view = view[os.write(3, view):]
    os._exit(0)


def compute(function: Callable[..., Any], *args: Any, seconds: float = 5.0) -> str:
    """``str(function(*args))``, computed in the locked child. Raises ``Failed`` if the code fails, and OSError if this machine cannot lock it up."""
    if platform.machine() != "x86_64":
        raise OSError("the list of system calls is for x86-64 only")
    ours, theirs = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.close(ours)
            _child(theirs, function, args, seconds)
        finally:
            os._exit(1)  # never back into the caller
    os.close(theirs)
    parts, size, end = [], 0, time.monotonic() + 2 * seconds  # the child's own limit is CPU time; this one is for a busy machine
    try:
        while (left := end - time.monotonic()) > 0 and select.select([ours], [], [], left)[0]:
            part = os.read(ours, 1 << 16)
            if not part:
                break
            parts.append(part)
            size += len(part)
            if size > ANSWER:
                raise Failed("the answer is too long")
        else:  # perhaps only a part of the answer has arrived
            raise Failed(f"no answer: more than {seconds:g} seconds")
    finally:
        os.close(ours)
        os.kill(child, signal.SIGKILL)  # nothing happens to a child that is done; one that only closed its pipe could wait for ever
        status = os.waitpid(child, 0)[1]
    answer = b"".join(parts)
    if answer[:1] != b"L":
        raise OSError(answer[1:].decode("utf-8", "replace") or f"the child ended before it was locked up (status {status})")
    kind, answer = answer[1:2], answer[2:]
    if status or not kind:
        raise Failed(f"no answer: {'more than %g seconds' % seconds if os.WIFSIGNALED(status) and os.WTERMSIG(status) in (signal.SIGKILL, signal.SIGXCPU) else f'status {status}'}")
    try:
        text = answer.decode("utf-8", "surrogatepass")
    except UnicodeDecodeError:
        raise Failed("the answer is not a text") from None
    if kind != b"R":
        raise Failed(text)
    return text
