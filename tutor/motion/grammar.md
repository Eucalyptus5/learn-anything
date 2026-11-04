## Grammar summary

A script is plain text, one statement per line, at most 160 lines and 16000 characters.
Blank lines are skipped, and # starts a comment that runs to the end of the line.
There are five statements: board, keep, a declaration, use pattern and step.

Order: board comes first, keep comes before any declaration, declarations and uses come
before the first step, and steps run 1, 2, 3 without gaps, at most 5 of them.

board names the board. Each board offers its regions:
full: stage. side: stage, side. compare: left, right. strip: stage, strip. code: code, stage.

    board side

keep names objects of the previous scene that stay on screen.

    keep ax, f from previous

A declaration is a name, =, a kind from the index, an optional value right after the kind,
then settings, each a key and its value, in any order. The kind's card names the keys it
takes and which are required.

    ax = axes x -3..3 y 0..9 in stage
    f = plot "x^2" on ax color primary label "f(x)"
    p = point on f at xs[k] label "guess" color highlight
    m = math "x_{k+1} = x_k - \alpha f'(x_k)" in side
    lr = dial 0.3 range 0.05..0.9 by 0.05 live

The keys are a closed list: on of at between to from into in below above beside left right
align x y z color size label side range by next count nodes edges items capacity level rate
reads code icon names phase wall react trail amplitude wavelength damping protons neutrons shells.
Attach with on x, of x or between (x, y). Place with in and a region of the board, or with
below, above, beside or align next to another object; never a coordinate or a size.
live is the one flag. Only a dial takes it, last on its line, and it lets the voice move
the dial while it speaks.

use pattern expands a pattern's blocks under one instance name. Every slot is filled.

    use pattern curve_descent as d with curve f, grad "2*x", start 2.6, rate lr

A step holds motions. A motion is its verb, its targets joined by commas, then its settings.
Motions joined by ; play together; then waits until the group before it ends; over clause
fits a motion to the spoken sentence it starts.
A step holds at most 4 groups joined by then, and a group at most 8 motions joined by ;.
In visit g, a or enqueue q, b the first target is the graph or queue and the rest are its
nodes or items.

    step 1: draw ax; draw f
    step 2: pop p then write m over clause
    step 3: walk k over clause; turn lr to 0.5
    step 4: visit g, a; enqueue q, b

Names: a letter, then letters, digits or underscores, at most 32 in all. A name is declared
on a line before any line that uses it. A name is never a setting key, live, a statement
word, a region, a role, a function or a constant. A name the picture writes draws each
underscore as a space, so two words are written will_pay; words are never run together or cut
to a letter.

Values
number: 1.5, -3, 2e-3. name: ax. index: xs[k] or xs[3], one name or one whole number in the
brackets. range: -6..12. vector: (6, 7.5). list: [a, b] or [(a, b), (b, c)].
Quoted text on one line is an expression, math or a label, as the card types the value.

A label shows a value the library computes when a name in braces stands in its text: {x}
and {y} of a point, {slope}, {x} and {y} of a tangent, {rate} of a flow, {level} and
{capacity} of a container, each of the object the label is on, or {lr} for a dial named lr.
It updates at every step, so write "x = {x}, f(x) = {y}", never a number that goes stale.

Expressions use numbers, names, + - * / ^, the comparisons < <= > >= == !=, an index xs[i]
counted from 0, a vector (a, b), the constants pi and e, and the functions sin cos tan asin
acos atan exp log sqrt abs sign floor ceil round atan2 clamp min max sum len diff.
Write 2*x, never 2x. A fractional index reads between items: xs[1.5] is halfway from xs[1]
to xs[2].

Math is TeX: \frac{a}{b}, x_k, x^2, \sum_{i=1}^{n}, \hat{y}, \alpha, \mathbb{R},
\text{words}, \sqrt{x}, \left( \right), \begin{pmatrix} a & b \\ c & d \end{pmatrix}, Greek
letters and symbols such as \leq \approx \cdot \to. Any other macro is refused.

color takes a theme role: primary, accent, muted, highlight or warning, never a colour code.
