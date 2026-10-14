"""Bounded opcode inspection of plain numeric NumPy pickles; no serialized calls run.

Does not use pickle.load/unpicklers. Globals are inert names; custom classes, object
arrays, persistent references and unsupported opcodes are refused.
"""

from __future__ import annotations

import math
import pickletools
import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Global:
    module: str
    name: str


class ArrayState:
    pass


def load_numeric(path, max_bytes):
    if path.stat().st_size > max_bytes:
        raise ValueError("Numeric pickle exceeds bounded parser byte limit")
    stack, memo, mark = [], {}, object()
    allowed = {Global("numpy", "dtype"), Global("numpy", "ndarray")}
    allowed.update(
        Global(module, name)
        for module in ("numpy.core.multiarray", "numpy._core.multiarray")
        for name in ("_reconstruct", "scalar")
    )
    allowed.update(
        Global(module, "_frombuffer") for module in ("numpy.core.numeric", "numpy._core.numeric")
    )

    def global_name(module, name):
        token = Global(module, name)
        if token not in allowed:
            raise ValueError(f"Refused serialized global {module}.{name}; numeric NumPy data only")
        return token

    def pop_mark():
        index = next((i for i in range(len(stack) - 1, -1, -1) if stack[i] is mark), None)
        if index is None:
            raise ValueError("Malformed pickle MARK stack")
        values = stack[index + 1 :]
        del stack[index:]
        return values

    def array(data, dtype, shape, order):
        if (
            not isinstance(data, (bytes, bytearray))
            or not isinstance(dtype, np.dtype)
            or dtype.hasobject
        ):
            raise ValueError("Only numeric array bytes and numeric dtype are supported")
        if (
            not isinstance(shape, tuple)
            or len(shape) > 32
            or not all(type(n) is int and 0 <= n <= max_bytes for n in shape)
        ):
            raise ValueError("Invalid numeric array shape")
        expected = math.prod(shape) * dtype.itemsize
        if expected > max_bytes or expected != len(data) or order not in ("C", "F"):
            raise ValueError("Invalid or excessive numeric array storage")
        return np.frombuffer(data, dtype=dtype).reshape(shape, order=order)

    def reduce(token, args):
        if not isinstance(token, Global) or not isinstance(args, tuple):
            raise ValueError("Serialized call refused")
        if token.name == "dtype":
            if (
                not args
                or not isinstance(args[0], str)
                or not re.fullmatch(r"[<>=|]?[bBiIuUfFcC?][0-9]{0,3}", args[0])
            ):
                raise ValueError("Only simple numeric dtypes supported")
            dtype = np.dtype(args[0])
            if dtype.hasobject or dtype.kind not in "biufc":
                raise ValueError("Object/string dtype refused")
            return dtype
        if token.name == "_reconstruct":
            if not args or args[0] != Global("numpy", "ndarray"):
                raise ValueError("Custom ndarray classes refused")
            return ArrayState()
        if token.name == "_frombuffer" and len(args) == 4:
            return array(*args)
        if token.name == "scalar" and len(args) == 2:
            return array(args[1], args[0], (), "C")
        raise ValueError("Unsupported serialized numeric constructor")

    with path.open("rb") as stream:
        for index, (opcode, arg, _) in enumerate(pickletools.genops(stream)):
            if index > 1_000_000:
                raise ValueError("Numeric pickle opcode limit exceeded")
            name = opcode.name
            if name in {"PROTO", "FRAME"}:
                continue
            if name == "STOP":
                if len(stack) != 1:
                    raise ValueError("Malformed final numeric pickle stack")
                return flatten(stack[0], max_bytes)
            if name == "MARK":
                stack.append(mark)
            elif name == "NONE":
                stack.append(None)
            elif name in {"NEWTRUE", "NEWFALSE"}:
                stack.append(name == "NEWTRUE")
            elif name in {
                "INT",
                "BININT",
                "BININT1",
                "BININT2",
                "LONG",
                "LONG1",
                "LONG4",
                "FLOAT",
                "BINFLOAT",
                "STRING",
                "UNICODE",
                "BINUNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE8",
                "BINSTRING",
                "SHORT_BINSTRING",
                "BINBYTES",
                "SHORT_BINBYTES",
                "BINBYTES8",
                "BYTEARRAY8",
            }:
                stack.append(arg)
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "TUPLE":
                stack.append(tuple(pop_mark()))
            elif name in {"TUPLE1", "TUPLE2", "TUPLE3"}:
                count = int(name[-1])
                values = tuple(stack[-count:])
                del stack[-count:]
                stack.append(values)
            elif name == "LIST":
                stack.append(pop_mark())
            elif name == "DICT":
                values = pop_mark()
                if len(values) % 2:
                    raise ValueError("Malformed numeric pickle dictionary")
                stack.append(dict(zip(values[::2], values[1::2], strict=False)))
            elif name == "APPEND":
                value = stack.pop()
                if type(stack[-1]) is not list:
                    raise ValueError("APPEND requires a plain list")
                stack[-1].append(value)
            elif name == "APPENDS":
                values = pop_mark()
                if type(stack[-1]) is not list:
                    raise ValueError("APPENDS requires a plain list")
                stack[-1].extend(values)
            elif name == "SETITEM":
                value, key = stack.pop(), stack.pop()
                if type(stack[-1]) is not dict:
                    raise ValueError("SETITEM requires a plain dictionary")
                stack[-1][key] = value
            elif name == "SETITEMS":
                values = pop_mark()
                if type(stack[-1]) is not dict or len(values) % 2:
                    raise ValueError("SETITEMS requires plain dictionary key/value pairs")
                stack[-1].update(zip(values[::2], values[1::2], strict=False))
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                memo[int(arg)] = stack[-1]
            elif name == "MEMOIZE":
                memo[len(memo)] = stack[-1]
            elif name in {"GET", "BINGET", "LONG_BINGET"}:
                stack.append(memo[int(arg)])
            elif name == "GLOBAL":
                stack.append(global_name(*arg.split(" ", 1)))
            elif name == "STACK_GLOBAL":
                symbol, module = stack.pop(), stack.pop()
                stack.append(global_name(module, symbol))
            elif name == "REDUCE":
                args, token = stack.pop(), stack.pop()
                stack.append(reduce(token, args))
            elif name == "BUILD":
                state = stack.pop()
                target = stack[-1]
                if isinstance(target, ArrayState) and isinstance(state, tuple) and len(state) == 5:
                    version, shape, dtype, fortran, data = state
                    if version != 1 or type(fortran) is not bool:
                        raise ValueError("Unsupported ndarray state")
                    stack[-1] = array(data, dtype, shape, "F" if fortran else "C")
                elif isinstance(target, np.dtype) and isinstance(state, tuple) and len(state) == 8:
                    if (
                        state[0] != 3
                        or state[1] not in ("<", ">", "=", "|")
                        or any(x is not None for x in state[2:5])
                    ):
                        raise ValueError("Structured/object dtype state refused")
                    stack[-1] = target.newbyteorder(state[1])
                else:
                    raise ValueError("Custom serialized object state refused")
            else:
                raise ValueError(f"Unsupported numeric pickle opcode: {name}")
    raise ValueError("Numeric pickle has no STOP")


def flatten(root, max_bytes):
    result, seen = {}, set()
    visits = 0

    def visit(value, key="tensor", depth=0):
        nonlocal visits
        visits += 1
        if visits > 100_000 or len(key) > 4096:
            raise ValueError("Numeric pickle expansion limit exceeded")
        if depth > 64:
            raise ValueError("Numeric pickle nesting limit exceeded")
        if isinstance(value, np.ndarray):
            if value.nbytes > max_bytes or value.dtype.hasobject:
                raise ValueError("Invalid or excessive numeric tensor")
            result[key] = value
        elif isinstance(value, (dict, list, tuple)):
            if id(value) in seen:
                raise ValueError("Cyclic numeric pickle data refused")
            seen.add(id(value))
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for child_key, child in items:
                if not isinstance(child_key, (str, int)):
                    raise ValueError("Weight dictionary keys must be strings or integers")
                visit(child, str(child_key) if key == "tensor" else f"{key}.{child_key}", depth + 1)
            seen.remove(id(value))
        elif not isinstance(value, (str, int, float, bool, bytes, type(None))):
            raise ValueError("Unsupported nonnumeric serialized weight value")

    visit(root)
    if not result:
        raise ValueError("No plain numeric NumPy tensors in pickle")
    return result
