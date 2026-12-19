"""Lab-style text for the regression half (Parts 0-4): part intros, 'What the controls
are doing' boxes, and guided experiments. build_page.py inserts these into the template.
Numbers quoted in checkpoints come from the page's own code at the default settings
(seed 381, exact 70/30 split, K = 5) and were checked against an independent Python fit."""

def tip(key, do, see):
    """One optional 'Try this' line: what to do, and what you will see (shown, not hidden)."""
    return f'''<div class="experiment" id="exp-{key}">
  <p class="prompt"><span class="tag do">Try this</span> {do} <button type="button" class="load" data-load="{key}">Show me</button></p>
  <details class="see"><summary>What you should see (answer)</summary><p>{see}</p></details>
</div>'''

def controls_box(items):
    rows = ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in items)
    return f'<details class="explain-box"><summary>What each control does</summary><dl>{rows}</dl></details>'

def own_words(part):
    return ''   # every author box is now written (green .author-text boxes); nothing left to fill

def experiments_block(items):
    return '<div class="experiments"><h3 class="exp-head">Try this (optional)</h3>' + '\n'.join(items) + '</div>'

# ---------------------------------------------------------------- Part 0
# Part 0 introduction: WRITTEN BY THE AUTHOR (final, approved in chat). Placed verbatim; do not edit.
PART0_AUTHOR = 'I am trying to predict two things on unseen data: a county’s life expectancy (a number, 3,060 counties) and whether a student drops out (yes/no, 4,424 students). Both matter because they help agencies and universities spot groups linked to higher risk early, and both follow the same explore → propose → benchmark/CV → tune workflow before we compare them. To use the page, move the controls in each part, use Try this or Show me the answer if you get stuck, and hit Restore defaults to reset.'
PAGE_INTRO = f'<p class="lead author-text" id="own-0">{PART0_AUTHOR}</p>\n<p class="caption">The random number generator on this page is the page\'s own, so a seed here does not reproduce a seed in R or Python. To use exactly the same rows in the replication scripts, download the partition from Part 3 or Part 7.</p>'

# ---------------------------------------------------------------- Part 1
# Part 1 opener: WRITTEN BY THE AUTHOR (final, approved in chat; 'art 1' typo fixed to 'Part 1'; em dashes changed to commas and the 'Going in,' opener dropped at the author's request). Placed verbatim; do not edit.
P1_AUTHOR = 'Part 1 shows the 3,060-county life expectancy data and five economic/access inputs before any model is fit. Use the region filter, the three Explore tabs (Distributions, Correlation matrix, Input versus output), and the histogram bins slider to see how values spread and move together. I expect lower median income, less education, and higher rurality to be linked to lower life expectancy, and income and education to overlap, so I’m looking for strong correlations and any curve or tail behavior that shapes the Part 2 candidates.'
P1_INTRO = f'<p class="author-text" id="own-1">{P1_AUTHOR}</p>'

P1_CONTROLS = controls_box([
    ('Counties shown', 'Shows all counties or one Census region in the charts. It is for exploring only: the models always use all 3,060 counties.'),
    ('Distribution explorer', 'Pick a variable to see how its values are spread out. The table gives the mean, median, standard deviation, minimum and maximum. Bins sets how many bars the histogram uses.'),
    ('Correlation matrix', 'Each cell is the correlation between two variables, from −1 (move in opposite directions) to +1 (move together). The outlined cell is the key input: the one most strongly related to life expectancy.'),
    ('Input versus output', 'Pick an input for the horizontal axis. Each dot is a county; point at it to see which. Tick the box to color the dots by region.'),
])

P1_EXPS = ''   # Try this prompts are inline: one in Part 3 (spline knots), one in Part 4 (tree depth)

# ---------------------------------------------------------------- Part 2
# Part 2 opener: WRITTEN BY THE AUTHOR (final, approved in chat, with the two default-setting notes added at the author's request). Placed verbatim; do not edit.
P2_AUTHOR = 'Part 2 lays out the four model groups competing on the county data: polynomials of degree 1 to 4 in income, a natural cubic spline in income, a linear model using all five inputs, and a regression tree with all five inputs (default max depth 4). The spline is a bit like a box plot in how its knots sit at the quartiles (with the default 3 knots), so each stretch holds roughly the same share of counties, except all of its pieces are fit together as one smooth curve with no sharp corners. I picked a regression tree because it is easy to follow and picture. It sends each county through yes/no splits into a final leaf and predicts that leaf\'s average training life expectancy. To explore it, click boxes in the tree diagram (or hit "Open every branch"), use the "Show the cuts tried on" menu, and check the two tabs. Pay attention to the first split on income (around $63.4k at the default seed), since that lines up with what I expected in Part 1.'
P2_INTRO = f'<p class="author-text" id="own-2">{P2_AUTHOR}</p>'

P2_CONTROLS = controls_box([
    ('The candidates table', 'Each row is one model: its inputs, its estimated equation or rule, how many numbers it had to estimate (parameters), and why it is on the list.'),
    ('x in the polynomials', 'Income measured in standard deviations from the average. x = 1 means a county about $16.6k richer than average. Using x instead of dollars keeps the powers of income on similar scales; the curve is the same either way.'),
    ('N₃(income) … in the spline', 'The building blocks of the spline\'s pieces. You do not need to read them; what matters is that they are joined at the bend points.'),
    ('Tree diagram', 'Click a box to open or close the branches under it. Final groups are colored: orange below the average county, blue above. Open every branch shows all of them.'),
    ('How the cut was chosen', 'For the selected box: the error after cutting its counties at every possible value of one input. The tree tries every input and keeps the single lowest point; the table lists each input\'s best cut.'),
    ('Which inputs the tree relies on', 'Each input\'s share of all the error the tree\'s cuts removed. A longer bar means the tree leans on that input more.'),
])

P2_EXPS = ''   # Try this prompts are inline: one in Part 3 (spline knots), one in Part 4 (tree depth)

# ---------------------------------------------------------------- Part 3
# Part 3 opener: WRITTEN BY THE AUTHOR (final, approved in chat; two fixes at the author's request: 'thousandths' for 'hundredths', split method vs training share separated; 'expected' added per the course notation rule). Placed verbatim; do not edit.
P3_AUTHOR = 'Part 3 starts with a 70/30 split at seed 381, where the seed makes the split and folds repeatable for anyone, and you can lock it, re-partition, choose an exact or coin-flip split, set the training share (50% to 90%), or set K from 2 to 20 (leave-one-out is slower, around 25 seconds). Only the training counties are split into K folds, while the holdout stays out. Each model is fit K times, leaving one fold out each time and averaging those errors into the cross-validated error used to pick the winner. The benchmark table shows expected in-sample error, cross-validated error for selection, and holdout error for reporting only, using RMSE because it is in years and punishes big misses more. Degree 2 wins the polynomial side under the 1% near-tie rule, and since the top models sit only thousandths of a year apart, the winner can shift with the seed. You can also check the error-vs.-degree and four-segments tabs, the fitted curves with the bend-point slider, and the parameter-space panel.'
P3_INTRO = f'<p class="author-text" id="own-3">{P3_AUTHOR}</p>'

P3_CONTROLS = controls_box([
    ('Seed and Lock seed', 'The seed decides which counties go to training and which to holdout. The same seed always gives the same split. Re-partition draws a new seed unless Lock seed is ticked.'),
    ('Split method', 'Exact puts exactly the chosen share in training. Coin flip gives each county that chance on its own, so the share is right on average but wobbles.'),
    ('Training share', 'How much of the data goes to training, from 50% to 90%.'),
    ('Number of folds K', 'How many folds cross-validation uses. Leave-one-out makes every training county its own fold; it takes about 25 seconds.'),
    ('Benchmark table', 'For every model: the expected in-sample error (on the training counties it was fitted to), the cross-validated error, and the holdout error (on the holdout counties). The highlighted row has the lowest cross-validated error; the grey row is the polynomial degree chosen.'),
    ('Fitted curves', 'Tick a box to draw that model\'s curve over the data. The numbers under each box are its in-sample and holdout errors. The bend-points slider changes the spline everywhere in Part 3.'),
    ('Parameter space', 'Every possible line has an error; together they form a bowl, and the best line is at the bottom (the cross). Pick a starting guess (step 1), a step size (step 2) and when to stop (step 3: maximum steps and how flat the slope must be), then press Run (step 4) to watch the computer walk downhill. The status card says whether it reached the bottom, overshot, or ran out of steps. Extras holds Skip to the end and Show the answer; Show the math holds the formulas and the error trace.'),
])

P3_EXPS = ''   # Try this prompts are inline: one in Part 3 (spline knots), one in Part 4 (tree depth)

# ---------------------------------------------------------------- Part 4
# Part 4 opener: WRITTEN BY THE AUTHOR (final, approved in chat; fixes: λ for 'lambda', 'barely changes anything', 'exactly zero', and 'expected' added per the course notation rule). Placed verbatim; do not edit.
P4_AUTHOR = "Part 4 tunes each model's flexibility with cross-validation on the same folds from Part 3, using ridge and lasso penalties (λ) for the polynomial and linear models, knot counts for the spline, and max depth for the tree, without elastic net. More flexibility lowers expected in-sample error, so I pick by cross-validated error using the Model menu, Penalty choice, slider, where-to-stop box, and the three tabs. Lasso can shrink coefficients to exactly zero using absolute values, while ridge squares them and only shrinks them closer to zero. Raising λ reduces complexity, which can lower expected out-of-sample error when a model overfits, though here tuning barely changes anything because the models are already simple relative to the training data, and that is still a valid result."
P4_INTRO = f'<p class="author-text" id="own-4">{P4_AUTHOR}</p>'

P4_CONTROLS = controls_box([
    ('Model', 'Which model to tune. The polynomial and the linear model use a penalty; the spline uses bend points; the tree uses depth.'),
    ('Penalty', 'Ridge shrinks every coefficient a little; lasso can remove inputs by setting their coefficients to exactly zero.'),
    ('Slider', 'The tuning value. For a penalty, the far left is λ = 0, no penalty, which gives exactly the Part 3 model.'),
    ('Show me the answer / Reset', 'Try to find the best setting yourself first. Show me the answer jumps to the value with the lowest cross-validated error, says how far your setting was from it, and outlines the number that decides it. Reset puts the defaults back and hides the answer again.'),
    ('Where to stop', 'The box beside the chart reads the in-sample, cross-validated and holdout errors at your setting, with arrows showing whether each went up or down on your last move. Stop at the setting with the lowest cross-validated error: the box turns teal there and otherwise says which way to go. In Quiz mode it gives no direction and only turns teal once you land on it.'),
    ('Error chart', 'Blue: in-sample error. Red dashed: cross-validated error, the one used to choose. The bright dashed line marks the tuned value; the grey one marks your setting.'),
    ('Coefficient paths', 'How each coefficient changes as λ grows. Lines that reach zero and stay there are inputs the lasso has removed.'),
    ('Constraint map', 'Shown for the polynomial: the penalty drawn as a region (a circle for ridge, a diamond for lasso) that the two coefficients must stay inside. The orange dot is where the error\'s rings first touch it.'),
])

P4_EXPS = ''   # Try this prompts are inline: one in Part 3 (spline knots), one in Part 4 (tree depth)
