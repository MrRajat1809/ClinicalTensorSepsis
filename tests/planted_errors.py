import inspect
import re
import sys


def plant_error(monkeypatch, places, right, wrong):
    between = r"""(?:\s|"\s*f?")*"""
    pattern = between.join(map(re.escape, re.findall(r"\w+|[^\w\s]", right)))
    functions = []
    for place in places:
        functions += (
            [f for f in vars(place).values() if inspect.isfunction(f) and f.__module__ == place.__name__]
            if inspect.ismodule(place)
            else [place]
        )
    count = 0
    for function in functions:
        source, found = re.subn(pattern, lambda _: wrong, inspect.getsource(function))
        if not found:
            continue
        count += found
        planted = {}
        exec(compile(source, "planted", "exec"), vars(sys.modules[function.__module__]), planted)
        for name, module in list(sys.modules.items()):
            if name.startswith(("clinicaltensorsepsis", "test_", "second_method")):
                for used_as, value in list(vars(module).items()):
                    if value is function:
                        monkeypatch.setattr(module, used_as, planted[function.__name__])
    assert count, f"the planted error no longer fits the code: {right}"
    return count
