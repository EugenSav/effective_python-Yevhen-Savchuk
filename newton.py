import argparse
import ast
import math
import operator
import sys


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def parse_function(expression):
    """Zamienia wyrażenie arytmetyczne z x w funkcję."""
    tree = ast.parse(expression, mode='eval').body

    def evaluate(node, x):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id == 'x':
            return x
        if isinstance(node, ast.UnaryOp):
            operation = OPERATORS.get(type(node.op))
            if operation is not None:
                return operation(evaluate(node.operand, x))
        if isinstance(node, ast.BinOp):
            operation = OPERATORS.get(type(node.op))
            if operation is not None:
                return operation(evaluate(node.left, x), evaluate(node.right, x))
        raise ValueError('Użyj x, liczb i operatorów +, -, *, / lub **.')

    return lambda x: evaluate(tree, x)


def newton(function, start=1.0, step=1e-5, max_steps=100, tolerance=1e-8):
    """Szuka rzeczywistego miejsca zerowego z dokładnością |f(x)|."""
    if not all(map(math.isfinite, (start, step, tolerance))):
        raise ValueError('Podaj skończone wartości parametrów.')
    if step <= 0 or tolerance <= 0 or max_steps < 1:
        raise ValueError('Krok, dokładność i limit iteracji muszą być dodatnie.')

    x = start
    for iteration in range(max_steps + 1):
        value = function(x)
        if not math.isfinite(value):
            raise ValueError('Wartość funkcji nie jest skończona.')
        if abs(value) <= tolerance:
            return x
        if iteration == max_steps:
            break
        derivative = (function(x + step) - value) / step
        if not math.isfinite(derivative) or derivative == 0:
            raise ValueError('Nie można wykonać kroku Newtona: problem z pochodną.')
        x -= value / derivative
    raise ValueError('Nie osiągnięto zadanej dokładności w limicie iteracji.')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Szukanie miejsc zerowych metodą Newtona.', add_help=False
    )
    parser.add_argument('--help', action='help', help='pokaż pomoc i zakończ')
    parser.add_argument('expression', help='wyrażenie, np. "x**2 - 2"')
    parser.add_argument('-x', '--start', type=float, default=1.0, help='punkt startowy')
    parser.add_argument('-h', '--step', type=float, default=1e-5, help='krok pochodnej')
    parser.add_argument('-n', '--max-steps', type=int, default=100, help='limit iteracji')
    parser.add_argument('-t', '--tolerance', type=float, default=1e-8, help='dokładność |f(x)|')
    args = parser.parse_args(argv)
    try:
        root = newton(parse_function(args.expression), args.start, args.step,
                      args.max_steps, args.tolerance)
    except (SyntaxError, ValueError, ArithmeticError, TypeError) as error:
        parser.exit(1, f'Błąd: {error}\n')
    print(f'Miejsce zerowe: {root:.12g}')


if __name__ == '__main__':
    sys.stdout.reconfigure(errors='replace')
    sys.stderr.reconfigure(errors='replace')
    main()
