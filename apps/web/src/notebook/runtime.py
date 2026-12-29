"""The Python side of the notebook. It runs inside Pyodide, in a worker.

All cells share the namespace of one module called `starter`. The exercise's tests import that module,
so they check exactly what is in the notebook, without any file being written.
"""

import ast
import contextlib
import functools
import io
import json
import linecache
import os
import re
import sys
import traceback
import types

HOME = "/exercise"

# Colours the page replaces, so that charts follow its light and dark theme.
STYLE = """
backend: module://notebook_backend
savefig.transparent: True
figure.figsize: 7.2, 3.4
figure.constrained_layout.use: True
font.size: 10
text.color: 010203
axes.labelcolor: 010203
axes.titlecolor: 010204
axes.titlesize: 11
axes.titlelocation: left
axes.edgecolor: 010205
axes.spines.top: False
axes.spines.right: False
axes.grid: True
axes.axisbelow: True
grid.color: 010206
grid.linewidth: 0.7
xtick.color: 010203
ytick.color: 010203
lines.linewidth: 2
legend.frameon: False
axes.prop_cycle: cycler('color', ['010207', '010208', '010209', '01020a', '01020b'])
"""

BACKEND = '''
import io, sys
from matplotlib.backend_bases import FigureManagerBase as FigureManager
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

def show(*args, **kwargs):
    import matplotlib.pyplot as plt
    for number in plt.get_fignums():
        out = io.StringIO()
        plt.figure(number).savefig(out, format="svg")
        sys.modules["notebook_backend"].send(out.getvalue())
    plt.close("all")
'''


class Stream(io.TextIOBase):
    """Sends what is printed to the page."""

    def __init__(self, send):
        self.send = send

    def writable(self):
        return True

    def write(self, text):
        self.send(text)
        return len(text)


class NeedsThreads(BaseException):
    """Something waits for another thread, and there is none. Not an Exception, so that no retry swallows it."""


def one_thread_only():
    """Python in the browser has a single thread. Work for other threads is done at once instead, one after another.

    That gives the same results, just not at the same time. Whatever would wait for another thread raises NeedsThreads.
    """
    import concurrent.futures
    import threading
    import time

    def start(thread):
        thread._started.set()
        try:
            thread.run()
        except Exception:  # noqa: BLE001, like a real thread: reported, and the others go on
            threading.excepthook(threading.ExceptHookArgs((*sys.exc_info(), thread)))

    class Pool(concurrent.futures.Executor):
        def __init__(self, max_workers=None, *args, initializer=None, initargs=(), **kwargs):
            if initializer:
                initializer(*initargs)

        def submit(self, function, /, *args, **kwargs):
            future, begin = Done(), time.monotonic()
            future.set_running_or_notify_cancel()
            try:
                future.set_result(function(*args, **kwargs))
            except Exception as error:  # noqa: BLE001, handed on by result()
                future.set_exception(error)
            future.seconds = time.monotonic() - begin
            return future

    class Done(concurrent.futures.Future):
        def result(self, timeout=None):
            if timeout is not None and self.seconds > timeout:
                raise NeedsThreads("giving up on something that takes too long needs a second thread")
            return super().result(timeout)

    def never(what):
        def wait(self, *args, **kwargs):
            raise NeedsThreads(what)
        return wait

    real_wait = threading.Condition.wait

    def wait(self, timeout=None):
        if timeout is None:
            raise NeedsThreads("wait")
        return real_wait(self, timeout)

    threading.Thread.start = start
    threading.Thread.join = lambda self, timeout=None: None
    threading.Thread.is_alive = lambda self: False
    threading.Barrier.wait = never("Barrier")
    threading.Condition.wait = wait
    concurrent.futures.ThreadPoolExecutor = Pool


def setup(files_json, send_text, send_figure):
    os.makedirs(HOME, exist_ok=True)
    os.chdir(HOME)
    for name, text in json.loads(files_json).items():
        with open(name, "w") as f:
            f.write(text)
    with open("/matplotlibrc", "w") as f:
        f.write(STYLE)
    os.environ["MATPLOTLIBRC"] = "/matplotlibrc"
    backend = types.ModuleType("notebook_backend")
    backend.send = send_figure
    backend.source = BACKEND
    # Matplotlib is only fetched when a cell needs it, so its backend is completed later.
    sys.modules["notebook_backend"] = backend
    sys.modules["starter"] = types.ModuleType("starter")
    sys.stdout = sys.stderr = Stream(send_text)
    one_thread_only()


def finish_backend():
    backend = sys.modules["notebook_backend"]
    if not hasattr(backend, "show"):
        exec(backend.source, backend.__dict__)


def explain(error, label):
    """The error as Python shows it, without the notebook's own frames."""
    trace = error.__traceback__
    while trace and not trace.tb_frame.f_code.co_filename.startswith("<cell"):
        trace = trace.tb_next
    text = "".join(traceback.TracebackException(type(error), error, trace).format()).rstrip()
    return {"type": type(error).__name__, "message": str(error), "text": text}


def run(code, label):
    """Runs a cell. Returns JSON: the value of its last line, or the error."""
    namespace = sys.modules["starter"].__dict__
    filename = f"<{label}>"
    # So that errors can quote the line.
    linecache.cache[filename] = (len(code), None, [line + "\n" for line in code.split("\n")], filename)
    result = {"value": None, "error": None}
    try:
        tree = ast.parse(code, filename)
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) and not code.rstrip().endswith(";") else None
        exec(compile(tree, filename, "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), filename, "eval"), namespace)
            if value is not None:
                namespace["_"] = value
                result["value"] = repr(value)[:20_000]
    except KeyboardInterrupt:
        result["error"] = {"type": "Stopped", "message": "", "text": ""}
    except BaseException as error:  # noqa: BLE001, also sys.exit() must not end the notebook
        result["error"] = explain(error, label)
    finally:
        if "matplotlib.pyplot" in sys.modules:
            with contextlib.suppress(KeyboardInterrupt):
                sys.modules["notebook_backend"].show()
    return json.dumps(result)


@functools.cache
def names_used(path):
    """For each test in a file: the names of the exercise's module that it uses, also through helpers."""
    with open(path) as f:
        tree = ast.parse(f.read())
    direct, calls = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        else:
            continue
        inside = list(ast.walk(node))
        used = {n.attr for n in inside if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "impl"}
        # getattr(impl, "name") and monkeypatch.setattr(impl, "name", ...)
        for n in inside:
            if isinstance(n, ast.Call) and len(n.args) > 1 and isinstance(n.args[0], ast.Name) and n.args[0].id == "impl" and isinstance(n.args[1], ast.Constant):
                used.add(n.args[1].value)
        # Fixtures are used by naming them as an argument.
        called = {n.id for n in inside if isinstance(n, ast.Name)} | {n.arg for n in inside if isinstance(n, ast.arg)}
        for name in names:
            direct[name], calls[name] = used, called
    result = {}
    for name in direct:
        seen, todo = set(), [name]
        while todo:
            at = todo.pop()
            if at in direct and at not in seen:
                seen.add(at)
                todo.extend(calls[at])
        result[name] = set().union(*(direct[at] for at in seen))
    return result


class Checks:
    """A pytest plugin: picks the tests of a cell and collects how they went."""

    def __init__(self, names):
        self.names, self.results = set(names), []

    def pytest_collection_modifyitems(self, items):
        if self.names:
            items[:] = [i for i in items if self.names & names_used(str(i.path)).get(getattr(i, "originalname", i.name), set())]

    def pytest_runtest_makereport(self, item, call):
        if call.when != "call" and call.excinfo is None:
            return
        name, case = getattr(item, "originalname", item.name), ""
        if "[" in item.name:
            case = item.name.split("[", 1)[1][:-1]
        entry = {"name": name.removeprefix("test_").replace("_", " "), "case": case, "state": "passed", "detail": ""}
        if call.excinfo is not None:
            entry.update(self.why(call.excinfo))
        self.results.append(entry)

    @staticmethod
    def why(excinfo):
        error = excinfo.value
        chain = error
        while chain is not None:
            if isinstance(chain, NotImplementedError):
                return {"state": "waiting", "detail": str(chain)}
            if isinstance(chain, AttributeError) and getattr(chain, "obj", None) is sys.modules["starter"]:
                return {"state": "waiting", "detail": str(chain.name)}
            if isinstance(chain, NeedsThreads):
                return {"state": "skipped", "detail": "Needs several threads at once, which Python in the browser does not have. It runs in the downloaded notebook."}
            chain = chain.__cause__ or chain.__context__
        # "<function f at 0x12ab>(3)" says no more than "f(3)", and where f comes from is known.
        text = re.sub(r"<(?:function|class) '?(?:starter\.)?([\w.]+)'?(?: at 0x[0-9a-f]+)?>", r"\1", str(error).strip())
        lines = [line for line in text.split("\n") if line.strip() and not re.search(r"where [\w.]+ = impl\.\w+$", line)]
        text = "\n".join(lines)
        if len(lines) > 9:
            text = "\n".join([*lines[:8], "…"])
        kind = type(error).__name__
        if kind != "AssertionError":
            text = f"{kind}: {text}" if text else kind
        inside = [e for e in excinfo.traceback if str(e.path).startswith("<cell") or e.frame.code.raw.co_filename.startswith("<cell")]
        where = ""
        if inside:
            where = f"{inside[-1].frame.code.raw.co_filename[1:-1]}, line {inside[-1].lineno + 1}"
        test = str(excinfo.traceback[-1].statement).strip() if not inside else ""
        return {"state": "failed", "detail": text or test, "where": where}


def check(names_json):
    """Runs the tests that use one of these names; all of them if the list is empty."""
    import pytest

    for name in [n for n in sys.modules if n.startswith("test_")]:
        del sys.modules[name]
    os.chdir(HOME)
    os.environ["PRACTICE_IMPL"] = "starter"
    checks, printed = Checks(json.loads(names_json)), io.StringIO()
    stopped = False
    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
        try:
            code = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=short", HOME], plugins=[checks])
            stopped = code == 2
        except KeyboardInterrupt:
            stopped = True
    names_used.cache_clear()
    problem = "" if checks.results or stopped or code in (0, 5) else printed.getvalue()[-2000:]
    return json.dumps({"results": checks.results, "stopped": stopped, "problem": problem})
