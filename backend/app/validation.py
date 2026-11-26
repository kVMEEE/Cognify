"""Deterministic arithmetic checks without executing generated Python."""
import ast
import math
import operator


def arithmetic_value(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("Calculation is too long")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError("Calculation is too complex")
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 12 or (left < 0 and right != int(right))):
                raise ValueError("Unsupported exponent")
            try:
                value = binary[type(node.op)](left, right)
            except (ZeroDivisionError, OverflowError) as exc:
                raise ValueError("Invalid arithmetic") from exc
        else:
            raise ValueError("Only numeric constants and arithmetic operators are permitted")
        if not math.isfinite(value) or abs(value) > 1e12:
            raise ValueError("Calculation exceeds numeric limits")
        return value
    return visit(tree.body)
