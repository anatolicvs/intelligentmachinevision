"""The story cells of the Kaggle notebooks of physical_ai/ (ours, Apache-2.0).

Each module holds TITLE (the heading of the notebook), INTRO (the first text cell) and CELLS: a list of
("markdown", text), ("sim", ENV, code) and ("helper", ENV, code) entries. ENV is a key of build_notebooks.ENVS:
"newton" or "pora". The builder puts the cells between the hidden setup cells and the appendix.

A sim cell runs in the pinned environment ENV (harness.Session); inside it, show(figure or image) and
show_gif(frames) put a picture below the cell. A helper cell runs the same way, but Kaggle hides its code: use it
for drawing and other code that does not teach the method. Its output stays visible.
"""


def md(text: str) -> tuple[str, str]:
    return ("markdown", text)


def sim(env: str, code: str) -> tuple[str, str, str]:
    return ("sim", env, code)


def helper(env: str, code: str) -> tuple[str, str, str]:
    return ("helper", env, code)
