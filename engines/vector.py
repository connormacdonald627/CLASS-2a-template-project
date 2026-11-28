from operator import add, sub, mul, truediv, gt, ge, lt, le
from typing import Any, Self, cast
import math


class Vector:
    def _components(self) -> tuple[float, ...]:
        return tuple(self.__dict__.values()) if hasattr(self, "__dict__") else ()

    def _new(self, *values: float) -> Self:
        return cast(Any, self.__class__)(*values)

    @staticmethod
    def _to_components(other, count: int) -> Any:
        if isinstance(other, Vector):
            return other._components()
        if isinstance(other, (int, float)):
            return (other,) * count
        return other

    def __iter__(self):
        return iter(self._components())

    def length(self) -> float:
        return math.hypot(*self._components())

    def dot(self, other) -> float:
        components = self._components()
        return sum(map(mul, components, self._to_components(other, len(components))))

    def cross(self, other) -> Self:
        components = self._components()
        other_components = self._to_components(other, len(components))
        return self._new(
            components[1] * other_components[2] - components[2] * other_components[1],
            components[2] * other_components[0] - components[0] * other_components[2],
            components[0] * other_components[1] - components[1] * other_components[0],
        )

    def lerp(self, other, factor) -> Self:
        components = self._components()
        count = len(components)
        other_components = self._to_components(other, count)
        blend = factor._components() if isinstance(factor, Vector) else (factor,) * count
        return self._new(
            *((1 - blend[k]) * components[k] + blend[k] * other_components[k] for k in range(count))
        )

    def __gt__(self, other) -> bool:
        components = self._components()
        return all(map(gt, components, self._to_components(other, len(components))))

    def __ge__(self, other) -> bool:
        components = self._components()
        return all(map(ge, components, self._to_components(other, len(components))))

    def __le__(self, other) -> bool:
        components = self._components()
        return all(map(le, components, self._to_components(other, len(components))))

    def __lt__(self, other) -> bool:
        components = self._components()
        return all(map(lt, components, self._to_components(other, len(components))))

    def __eq__(self, other) -> bool:
        components = self._components()
        return all(
            abs(left - right) <= 1e-8 + 1e-5 * abs(right)
            for left, right in zip(components, self._to_components(other, len(components)))
        )

    def __add__(self, other) -> Self:
        components = self._components()
        return self._new(*map(add, components, self._to_components(other, len(components))))

    __radd__ = __add__

    def __sub__(self, other) -> Self:
        components = self._components()
        return self._new(*map(sub, components, self._to_components(other, len(components))))

    def __rsub__(self, other) -> Self:
        components = self._components()
        return self._new(*map(sub, self._to_components(other, len(components)), components))

    def __mul__(self, other) -> Self:
        components = self._components()
        return self._new(*map(mul, components, self._to_components(other, len(components))))

    __rmul__ = __mul__

    def __truediv__(self, other) -> Self:
        components = self._components()
        return self._new(*map(truediv, components, self._to_components(other, len(components))))

    def __rtruediv__(self, other) -> Self:
        components = self._components()
        return self._new(*map(truediv, self._to_components(other, len(components)), components))

    def __neg__(self) -> Self:
        return self._new(*(-value for value in self._components()))


class Vector4(Vector):
    def __init__(self, x: float, y: float | None = None, z: float | None = None, w: float | None = None) -> None:
        if y is None and z is None and w is None:
            self.x = self.y = self.z = self.w = x
        else:
            self.x = x
            self.y = 0.0 if y is None else y
            self.z = 0.0 if z is None else z
            self.w = 0.0 if w is None else w

    def _components(self) -> tuple[float, ...]:
        return (self.x, self.y, self.z, self.w)


class Vector3(Vector):
    def __init__(self, x: float, y: float | None = None, z: float | None = None) -> None:
        if y is None and z is None:
            self.x = self.y = self.z = x
        else:
            self.x = x
            self.y = 0.0 if y is None else y
            self.z = 0.0 if z is None else z

    def _components(self) -> tuple[float, ...]:
        return (self.x, self.y, self.z)


class Vector2(Vector):
    def __init__(self, x: float, y: float | None = None) -> None:
        if y is None:
            self.x = self.y = x
        else:
            self.x = x
            self.y = y

    def _components(self) -> tuple[float, ...]:
        return (self.x, self.y)