# How to write a chapter

A chapter explains one idea. A reader changes a number and sees what happens.
[`content/chapter_template.py`](content/chapter_template.py) is a complete small chapter: `./book new` copies it.
[`robotics/06_kalman_1d.py`](robotics/06_kalman_1d.py) is a full example.

## The parts

| Part | What it holds |
|---|---|
| `with app.setup:` | the imports: `numpy`, and `scipy` if you need it |
| `@app.function` | the mathematics as small functions, and tests with names that start with `test_` |
| `@app.cell` | what the reader sees: text, formula, plot |

The page runs in a browser. So a chapter reads no files and uses no network.

## The text

1. Start with the problem of a robot that needs the idea.
2. Explain the idea in everyday words. Then show the formula.
3. Ask the reader to predict a result before the drag.
4. Say what the plot shows.
5. Write short sentences.
6. Take each number in the text from a function, not from memory.
7. Name the source of a formula: a book, a paper or a file of this repository.

## The formula

`\tangle{name}` makes a number that the reader can drag. `\note{name}{...}` puts a label beside it.
Choose the smallest and the largest value so that every position gives a valid plot.
The color tells the role of a number. It is the same in every chapter:

| Role | Color | Examples |
|---|---|---|
| state | `#246bce` blue | position, angle, mean, value |
| uncertainty | `#b45b1b` orange | variance, noise, error |
| data | `#147a68` green | measurement, reward, sample |
| weight | `#a23b78` pink | gain, learning rate, probability |
| model | `#6f5cbd` purple | length, horizon, discount |

A formula in a text or in the title of a fold-out stands between dollar signs: `$J_m = 2$`.
The answer options of a quiz show plain text only. Use characters there: `Jₘ`, `N²`, `Aᵀ`.

## The tests

Compare a formula with a second way to get the number: a sum, a simulation or a value from a book.
`./book check perception/09` runs the tests.

## Numbers of a lesson

A chapter can quote a number that a lesson of this repository measured.
The page reads no file. So the chapter keeps the number in `course_numbers()`, with its results file and its key.
`tests/test_course_numbers.py` compares each value with its file.
[`robotics/28_pose_localization.py`](robotics/28_pose_localization.py) shows the form.

## The long form

Most chapters of the book also have a quiz, a map of the ideas, derivations and recall questions.
These parts are optional. `./book check --full perception/09` checks them:

| Function in the chapter | Returns |
|---|---|
| `given_truths()` | the facts that the chapter starts from: `(id, label, statement)` |
| `idea_map()` | which idea needs which: `(id, label, parents)` |
| `quiz_cards()` | the questions, with the right answer first |
| `recall_cards()` | questions and answers for the recall app |

The full check needs headless Chrome. The notes at the top of [`check.py`](check.py) list its rules.
