"""Assemble index.html: embed the cleaned CSVs into build/template.html.
Run from the project folder: python build/build_page.py [author name]"""
import csv, json, os, sys
from html import escape as html_escape
read_or = lambda p: open(p, encoding='utf-8').read() if os.path.exists(p) else 'Not written yet.'

def load(path):
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.reader(f)
        cols = next(r)
        rows = []
        for row in r:
            out = []
            for v in row:
                try:
                    x = float(v)
                    out.append(int(x) if x.is_integer() and '.' not in v else x)
                except ValueError:
                    out.append(v)
            rows.append(out)
    return {'cols': cols, 'rows': rows}

author = sys.argv[1] if len(sys.argv) > 1 else 'Andrew Lennon'
sc = load('data/clean/county_health_clean.csv')
fi = sc['cols'].index('fips')                    # keep FIPS as a text code, not a number
sc['rows'] = [[str(v).zfill(5) if i == fi else v for i, v in enumerate(r)] for r in sc['rows']]
dr = load('data/clean/dropout_clean.csv')

html = open('build/template.html', encoding='utf-8').read()
JS_FILES = ['shared.js', 'models.js', 'penalized.js', 'part1.js', 'partition.js', 'part3_bench.js', 'part2.js', 'tree_viz.js', 'bowl3d.js', 'part3_param.js', 'part4.js', 'lab.js', 'cls_models.js', 'part5.js', 'part7.js', 'part8.js', 'export.js', 'reveal.js', 'ui_inputs.js']   # inlined in this order
app_js = '\n\n'.join(open('build/js/' + f, encoding='utf-8').read() for f in JS_FILES)
html = html.replace('__APP_JS__', app_js)
sys.path.insert(0, 'build')
import content_reg as C
def fold_intro(s):
    """Keep the first paragraph (and the list it introduces) visible; fold the rest under 'Read more'."""
    end = s.find('</p>')
    if end < 0: return s
    end += 4
    if s[:end].rstrip().endswith(':</p>'):
        for tag in ('</ul>', '</ol>'):
            j = s.find(tag, end)
            if j >= 0 and s[end:j].lstrip().startswith(('<ul', '<ol')): end = j + len(tag); break
    rest = s[end:].strip()
    return s[:end] + (f'\n<details class="more-text"><summary>Read more</summary>{rest}</details>' if rest else '')
for _n in ('PAGE_INTRO', 'P1_INTRO', 'P2_INTRO', 'P3_INTRO', 'P4_INTRO'):
    setattr(C, _n, fold_intro(getattr(C, _n)))
import content_eli5 as E
html = html.replace('__ELI5_JSON__', json.dumps(E.ELI5, ensure_ascii=False))
html = html.replace('__PAGE_INTRO__', C.PAGE_INTRO)
for n in [1, 2, 3, 4]:
    html = (html.replace(f'__P{n}_INTRO__', getattr(C, f'P{n}_INTRO')).replace(f'__OWN_{n}__', C.own_words(n))
                .replace(f'__P{n}_CONTROLS__', getattr(C, f'P{n}_CONTROLS')).replace(f'__P{n}_EXPS__', getattr(C, f'P{n}_EXPS')))
html = (html.replace('__COUNTY__', json.dumps(sc, separators=(',', ':')))
            .replace('__DROPOUT__', json.dumps(dr, separators=(',', ':')))
            .replace('__AUTHOR__', author)
            .replace('__R_SCRIPT__', html_escape(read_or('scripts/replication.R')))
            .replace('__PY_SCRIPT__', html_escape(read_or('scripts/replication.py'))))
open('index.html', 'w', encoding='utf-8').write(html)
print('index.html written,', len(html) // 1024, 'KB')
