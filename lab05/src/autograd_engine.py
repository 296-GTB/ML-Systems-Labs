import math


class Value:

    def __init__(self, data, parents=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents
        self.op = op
        self._backward = lambda: None

    @staticmethod
    def convert(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        other = self.convert(other)
        out = Value(
            self.data + other.data,
            (self, other), "+"
        )

        def backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = backward
        return out

    def __mul__(self, other):
        other = self.convert(other)
        out = Value(
            self.data * other.data,
            (self, other), "*"
        )

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = backward
        return out

    def __pow__(self, power):
        out = Value(
            self.data ** power,
            (self,), f"**{power}"
        )

        def backward():
            self.grad += (
                power * self.data ** (power - 1)
                * out.grad
            )

        out._backward = backward
        return out

    def relu(self):
        out = Value(
            max(0.0, self.data),
            (self,), "ReLU"
        )

        def backward():
            self.grad += (
                float(self.data > 0) * out.grad
            )

        out._backward = backward
        return out

    def sigmoid(self):
        if self.data >= 0:
            s = 1 / (1 + math.exp(-self.data))
        else:
            e = math.exp(self.data)
            s = e / (1 + e)

        out = Value(s, (self,), "sigmoid")

        def backward():
            self.grad += s * (1 - s) * out.grad

        out._backward = backward
        return out

    def log(self):
        out = Value(
            math.log(self.data),
            (self,), "log"
        )

        def backward():
            self.grad += out.grad / self.data

        out._backward = backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self.convert(other))

    def __rsub__(self, other):
        return self.convert(other) + (-self)

    def __truediv__(self, other):
        return self * self.convert(other) ** -1

    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        topo = []
        visited = set()

        def visit(node):
            if node not in visited:
                visited.add(node)

                for parent in node.parents:
                    visit(parent)

                topo.append(node)

        visit(self)

        for node in topo:
            node.grad = 0.0

        self.grad = 1.0

        for node in reversed(topo):
            node._backward()
