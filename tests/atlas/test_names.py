"""Names that would break Atlas only once somebody presses the button."""
import ast
from pathlib import Path

ATLAS = Path(__file__).resolve().parents[2] / "scripts" / "modules" / "atlas"


def _clashes(tree) -> list[str]:
    """What a class both defines as a function and sets on itself: calling it then fails."""
    out = []
    for c in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        called = {f.name for f in c.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and not any("setter" in ast.unparse(x) or "property" in ast.unparse(x) for x in f.decorator_list)}
        kept = {t.attr for n in ast.walk(c) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) for top in (n.targets if isinstance(n, ast.Assign) else [n.target]) for t in ast.walk(top)
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" and isinstance(t.ctx, ast.Store)}
        out += [f"{c.name}.{k}" for k in called & kept]
    return out


def test_nothing_kept_on_an_object_has_the_name_of_what_it_does():
    assert _clashes(ast.parse("class A:\n def b(self): pass\n def __init__(self): self.a, self.b = 1, 2")) == ["A.b"]
    bad = {f.name: c for f in ATLAS.rglob("*.py") if (c := _clashes(ast.parse(f.read_text(encoding="utf-8"))))}
    assert not bad, bad


def _remembered(tree) -> list[str]:
    """Settings nobody sees in a dialog that Blender would hand on to the next press of the same button, such as Shift from the click before."""
    out = []
    for c in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and "Operator" in " ".join(map(ast.unparse, n.bases))):
        for a in c.body:
            if isinstance(a, ast.AnnAssign) and isinstance(a.annotation, ast.Call) and ast.unparse(a.annotation.func).endswith("Property"):
                k = {w.arg: ast.unparse(w.value) for w in a.annotation.keywords}
                if ("name" not in k or "HIDDEN" in k.get("options", "")) and "SKIP_SAVE" not in k.get("options", ""):
                    out.append(f"{c.name}.{a.target.id}")
    return out


def test_no_button_remembers_how_it_was_pressed_last():
    assert _remembered(ast.parse("class A(bpy.types.Operator):\n extend: BoolProperty()\n size: StringProperty(name='Size')")) == ["A.extend"]
    bad = {f.name: c for f in (ATLAS / "ui").glob("*.py") if (c := _remembered(ast.parse(f.read_text(encoding="utf-8"))))}
    assert not bad, bad
