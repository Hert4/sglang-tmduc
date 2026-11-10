"""wrap_graph must not need the stepquant package when stepquant is off (no writeback tasks)."""
import ast, sys
src = open("python/sglang/srt/mem_cache/stepquant_state.py").read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "wrap_graph")
ns = {}
exec(compile(ast.Module([fn], []), "wrap_graph", "exec"), ns)
g = object()
assert ns["wrap_graph"](g, []) is g and "stepquant" not in sys.modules
print("ok")
