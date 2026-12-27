"""AST-whitelisted deterministic calculation scratchpad for Browser-CUA (RUA v6).

Permits pure arithmetic, boolean/comparison logic, bounded comprehensions, set/list
aggregation, and ISO calendar-date differences (`days_between('YYYY-MM-DD', 'YYYY-MM-DD')`)
with zero imports, zero attribute access, and zero filesystem or network surface.
"""
from __future__ import annotations

import ast
import datetime
import operator
from typing import Any

_MAX_AST_NODES = 600
_MAX_COLLECTION_LEN = 5000
_MAX_COMP_ITERS = 25000
_MAX_EXPONENT = 100

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def days_between(date1: str, date2: str) -> int:
    """Exact signed calendar days `(date2 - date1).days` between two YYYY-MM-DD dates."""
    d1 = datetime.date.fromisoformat(str(date1).strip()[:10])
    d2 = datetime.date.fromisoformat(str(date2).strip()[:10])
    return (d2 - d1).days


def _bounded_range(*args: int) -> range:
    r = range(*[int(a) for a in args])
    if len(r) > _MAX_COLLECTION_LEN:
        raise ValueError(f"range() length {len(r)} exceeds limit {_MAX_COLLECTION_LEN}")
    return r


_SAFE_FUNCS: dict[str, Any] = {
    "sum": sum,
    "len": len,
    "min": min,
    "max": max,
    "round": round,
    "abs": abs,
    "sorted": sorted,
    "set": set,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "any": any,
    "all": all,
    "enumerate": enumerate,
    "zip": zip,
    "range": _bounded_range,
    "days_between": days_between,
}


class _SafeEvaluator:
    def __init__(self) -> None:
        self.comp_iters = 0

    def eval_node(self, node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Expression):
            return self.eval_node(node.body, env)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)) or node.value is None:
                return node.value
            if isinstance(node.value, str):
                if len(node.value) > 4000:
                    raise ValueError("String literal too long")
                return node.value
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_FUNCS:
                return _SAFE_FUNCS[node.id]
            raise ValueError(f"Unknown identifier: {node.id!r}")

        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            return op_fn(self.eval_node(node.operand, env))

        if isinstance(node, ast.BinOp):
            left = self.eval_node(node.left, env)
            right = self.eval_node(node.right, env)
            if isinstance(node.op, ast.Pow):
                if isinstance(right, (int, float)) and abs(right) > _MAX_EXPONENT:
                    raise ValueError(f"Exponent {right} exceeds limit {_MAX_EXPONENT}")
                return left**right
            if isinstance(node.op, ast.BitOr) and isinstance(left, (set, dict)) and isinstance(right, (set, dict)):
                return left | right
            if isinstance(node.op, ast.BitAnd) and isinstance(left, set) and isinstance(right, set):
                return left & right
            op_fn = _BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
            if isinstance(left, (str, list, tuple)) and isinstance(node.op, ast.Mult):
                if isinstance(right, int) and right * len(left) > _MAX_COLLECTION_LEN:
                    raise ValueError("Sequence repetition exceeds limit")
            return op_fn(left, right)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val: Any = True
                for v in node.values:
                    val = self.eval_node(v, env)
                    if not val:
                        return val
                return val
            if isinstance(node.op, ast.Or):
                val = False
                for v in node.values:
                    val = self.eval_node(v, env)
                    if val:
                        return val
                return val
            raise ValueError("Disallowed BoolOp")

        if isinstance(node, ast.Compare):
            left = self.eval_node(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                cmp_fn = _CMP_OPS.get(type(op))
                if cmp_fn is None:
                    raise ValueError(f"Disallowed comparison: {type(op).__name__}")
                right = self.eval_node(comp, env)
                if not cmp_fn(left, right):
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            return (
                self.eval_node(node.body, env)
                if self.eval_node(node.test, env)
                else self.eval_node(node.orelse, env)
            )

        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if len(node.elts) > _MAX_COLLECTION_LEN:
                raise ValueError("Collection literal too large")
            items = [self.eval_node(e, env) for e in node.elts]
            if isinstance(node, ast.Tuple):
                return tuple(items)
            if isinstance(node, ast.Set):
                return set(items)
            return items

        if isinstance(node, ast.Dict):
            if len(node.keys) > _MAX_COLLECTION_LEN:
                raise ValueError("Dict literal too large")
            out: dict[Any, Any] = {}
            for k, v in zip(node.keys, node.values):
                if k is None:
                    raise ValueError("Dict unpacking not allowed")
                out[self.eval_node(k, env)] = self.eval_node(v, env)
            return out

        if isinstance(node, ast.Subscript):
            target = self.eval_node(node.value, env)
            sl = node.slice
            if isinstance(sl, ast.Slice):
                lo = self.eval_node(sl.lower, env) if sl.lower else None
                hi = self.eval_node(sl.upper, env) if sl.upper else None
                st = self.eval_node(sl.step, env) if sl.step else None
                return target[slice(lo, hi, st)]
            return target[self.eval_node(sl, env)]

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            results: list[Any] = []
            self._run_generators(node.generators, 0, env, lambda local_env: results.append(self.eval_node(node.elt, local_env)))
            if isinstance(node, ast.SetComp):
                return set(results)
            return results

        if isinstance(node, ast.DictComp):
            res_dict: dict[Any, Any] = {}

            def _emit(local_env: dict[str, Any]) -> None:
                res_dict[self.eval_node(node.key, local_env)] = self.eval_node(node.value, local_env)

            self._run_generators(node.generators, 0, env, _emit)
            return res_dict

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                fn_label = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise ValueError(f"Disallowed function call: {fn_label}")
            fn = _SAFE_FUNCS[node.func.id]
            args = [self.eval_node(a, env) for a in node.args]
            kwargs = {}
            for kw in node.keywords:
                if kw.arg is None:
                    raise ValueError("**kwargs unpacking not allowed")
                kwargs[kw.arg] = self.eval_node(kw.value, env)
            return fn(*args, **kwargs)

        raise ValueError(f"Disallowed syntax in run_calc: {type(node).__name__}")

    def _bind_target(self, target: ast.AST, val: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            if target.id.startswith("_"):
                raise ValueError("Leading underscore variable names are disallowed")
            env[target.id] = val
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            seq = list(val)
            if len(seq) != len(target.elts):
                raise ValueError(f"Cannot unpack {len(seq)} items into {len(target.elts)} targets")
            for sub_t, sub_v in zip(target.elts, seq):
                self._bind_target(sub_t, sub_v, env)
            return
        raise ValueError(f"Disallowed loop target: {type(target).__name__}")

    def _run_generators(
        self,
        gens: list[ast.comprehension],
        idx: int,
        env: dict[str, Any],
        on_yield: Any,
    ) -> None:
        if idx >= len(gens):
            on_yield(env)
            return
        gen = gens[idx]
        if gen.is_async:
            raise ValueError("Async comprehensions not allowed")
        iterable = self.eval_node(gen.iter, env)
        for item in iterable:
            self.comp_iters += 1
            if self.comp_iters > _MAX_COMP_ITERS:
                raise ValueError(f"Comprehension iteration cap ({_MAX_COMP_ITERS}) exceeded")
            sub_env = dict(env)
            self._bind_target(gen.target, item, sub_env)
            if all(bool(self.eval_node(cond, sub_env)) for cond in gen.ifs):
                self._run_generators(gens, idx + 1, sub_env, on_yield)


def safe_eval_calc(expr: str) -> str:
    """Evaluate a pure mathematical/aggregation expression safely and format the exact result."""
    cleaned = (expr or "").strip()
    if not cleaned:
        raise ValueError("Empty expression")
    tree = ast.parse(cleaned, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"Expression too complex ({node_count} AST nodes > {_MAX_AST_NODES})")
    val = _SafeEvaluator().eval_node(tree, {})
    if isinstance(val, float):
        return f"{val:.6f}".rstrip("0").rstrip(".") if ("." in f"{val:.6f}") else repr(val)
    return repr(val)
