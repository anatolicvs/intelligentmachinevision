# hw1 self-check harness

The notebooks ship with 81 `# TODO: implement` stubs and **no tests**, so on your own you
cannot tell a correct implementation from one that merely runs. This harness closes that
loop: it reads your notebooks and checks every function against its documented contract.

It never edits your notebooks, and it contains **no solutions** — only checks and hints.

## Run it

```bash
pixi run hw1-check              # check everything
pixi run hw1-check-ex1          # just ex1
pixi run hw1-progress           # how far through am I?
```

## Read the output

| Result | Meaning |
| --- | --- |
| `PASSED`  | correct — move on |
| `FAILED`  | you implemented it, but it's wrong; the assertion message says *what* concept broke |
| `SKIPPED` | still a TODO; you haven't written it yet |

A fresh notebook is **all skipped**. You are done when nothing is skipped and nothing failed.
Each run ends with a progress bar per exercise and the names of the next TODOs to tackle.

## The loop that actually works

1. **Read the markdown cell above the function.** It states the conventions the tests enforce
   — e.g. in ex1 attention `mask == True` means *invalid*, while in ex2 padding
   `padding_mask == True` means *this is padding*. Getting a convention backwards is the most
   common source of a confusing failure.
2. **Read the docstring as a spec.** "return a copy", "no Python loops", "must be numerically
   stable", "same dtype and device as x" are all graded requirements, and all tested here.
3. **Write the function, run its cell.** The cell below most functions calls it once, so you
   get an immediate shape/dtype answer.
4. **Run the self-check for that exercise.** Fix what's red, repeat.

## Debugging inside Jupyter

These are the moves worth having in your fingers:

```python
x.shape, x.dtype, x.device      # the three questions behind most PyTorch bugs
x.stride(), x.is_contiguous()   # why did .view() just throw?
x.data_ptr() == y.data_ptr()    # is this a view or a copy?

torch.linspace?                 # docstring inline
torch.linspace??                # full source

%debug                          # after an exception: drop into a post-mortem debugger
```

**Compare against the reference.** For nearly every function here, PyTorch already has a
built-in that does the same thing. Write your version, then check it:

```python
torch.allclose(my_layernorm(x), torch.nn.LayerNorm(D)(x))
```

That habit — implement, then diff against a trusted reference — is what these tests do
mechanically, and it's the one to keep after the homework.

**Cells run in the order you execute them, not top to bottom.** If a function behaves like an
older version of itself, you edited the cell but didn't re-run it. When results stop making
sense, *Kernel → Restart & Run All* and see whether the problem survives. The self-check is
immune to this: it re-reads the `.ipynb` from disk every run, so it always sees your **saved**
code. Save the notebook (Ctrl/Cmd-S) before running it.

## Before you submit

- **Never rename a function or change a signature** — the Gradescope autograder imports them
  by exact name. The harness flags a renamed symbol in red rather than silently skipping it.
- Some functions ban a shortcut (`nn.CrossEntropyLoss`, `nn.Dropout`, Python loops, the
  `random` module). Those bans are checked here by reading your source, as the autograder does.
- Strip any plotting/debugging imports you added before uploading.
- ex3 and ex4 also need **plots and a video** — the harness can't check those; see the
  homework README.

## How it works

`nbload.py` parses each notebook with `ast` and executes **only** the imports, `def`s and
`class`es — never the demo calls, the MNIST download or the training loops. That's why one
unimplemented TODO can't hide the other 80, and why running the checks never downloads a
dataset. `conftest.py` turns a `NotImplementedError` into a skip, so "not written yet" and
"written wrong" stay visually distinct.
