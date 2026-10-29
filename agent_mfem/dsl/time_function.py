"""Restricted time expressions and conservative interval bounds; no eval/exec."""
from __future__ import annotations

import ast
from functools import lru_cache
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_FUNCTIONS = {'sin':math.sin,'cos':math.cos,'exp':math.exp}
_BINARY = (ast.Add,ast.Sub,ast.Mult,ast.Div)


@lru_cache(maxsize=256)
def _parse(expression):
    try:
        tree = ast.parse(expression,mode='eval').body
    except (SyntaxError,ValueError,RecursionError) as exc:
        raise ValueError('Invalid time expression syntax') from exc
    if len(list(ast.walk(tree)))>80:
        raise ValueError('Time expression exceeds 80 AST nodes')
    def validate(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            try:
                valid = math.isfinite(float(node.value))
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError('Expression numbers must be finite')
        elif isinstance(node,ast.Name) and node.id in ('t','pi'):
            pass
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            validate(node.operand)
        elif isinstance(node,ast.BinOp) and isinstance(node.op,_BINARY):
            validate(node.left); validate(node.right)
        elif (isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
              and node.func.id in _FUNCTIONS and len(node.args)==1 and not node.keywords):
            validate(node.args[0])
        else:
            raise ValueError('Only numbers, t, pi, + - * /, sin/cos/exp(single argument) are supported')
    validate(tree)
    return tree


def _bounds(node,start,end):
    if isinstance(node,ast.Constant):
        value = float(node.value)
        return value,value
    if isinstance(node,ast.Name):
        return (start,end) if node.id=='t' else (math.pi,math.pi)
    if isinstance(node,ast.UnaryOp):
        lo,hi = _bounds(node.operand,start,end)
        return (-hi,-lo) if isinstance(node.op,ast.USub) else (lo,hi)
    if isinstance(node,ast.BinOp):
        a,b = _bounds(node.left,start,end)
        c,d = _bounds(node.right,start,end)
        if isinstance(node.op,ast.Add):
            return a+c,b+d
        if isinstance(node.op,ast.Sub):
            return a-d,b-c
        if isinstance(node.op,ast.Mult):
            candidates = (a*c,a*d,b*c,b*d)
        else:
            if c<=0<=d:
                raise ValueError('Time expression denominator may reach zero in the simulated interval')
            candidates = (a/c,a/d,b/c,b/d)
        return min(candidates),max(candidates)
    lo,hi = _bounds(node.args[0],start,end)
    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError('Nonfinite intermediate expression bounds')
    function = node.func.id
    if function=='exp':
        return math.exp(lo),math.exp(hi)
    if hi-lo>=2*math.pi:
        return -1.,1.
    values = [_FUNCTIONS[function](lo),_FUNCTIONS[function](hi)]
    shift = math.pi/2 if function=='sin' else 0.
    for n in range(math.ceil((lo-shift)/math.pi),math.floor((hi-shift)/math.pi)+1):
        values.append(1. if n%2==0 else -1.)
    return min(values),max(values)


def _cpp(node):
    if isinstance(node,ast.Constant):
        return repr(float(node.value))
    if isinstance(node,ast.Name):
        return 't' if node.id=='t' else repr(math.pi)
    if isinstance(node,ast.UnaryOp):
        return f"({'-' if isinstance(node.op,ast.USub) else '+'}{_cpp(node.operand)})"
    if isinstance(node,ast.BinOp):
        operator = {ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(node.op)]
        return f'({_cpp(node.left)} {operator} {_cpp(node.right)})'
    return f'std::{node.func.id}({_cpp(node.args[0])})'


class TimeExpression(BaseModel):
    model_config = ConfigDict(extra='forbid',frozen=True)
    type: Literal['expression'] = 'expression'
    expression: str = Field(...,min_length=1,max_length=256,
                            description='Scalar formula in the containing field units; t is seconds. '
                            'Allowed: numbers, t, pi, + - * / and sin/cos/exp. Example: 100*sin(pi*t/40).')

    @field_validator('expression')
    @classmethod
    def validate_expression(cls,value):
        value = value.strip()
        _parse(value)
        return value

    def bounds(self,start,end):
        if not all(math.isfinite(t) for t in (start,end)) or start<0 or end<start:
            raise ValueError('Finite nonnegative ordered time interval required')
        try:
            result = _bounds(_parse(self.expression),start,end)
        except (OverflowError,ZeroDivisionError) as exc:
            raise ValueError('Time expression has nonfinite values') from exc
        if not all(math.isfinite(v) for v in result):
            raise ValueError('Time expression has nonfinite bounds')
        return result

    def evaluate(self,t):
        return self.bounds(t,t)[0]

    def to_cpp(self):
        return _cpp(_parse(self.expression))
