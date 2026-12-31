"""Build independent bilingual documentation and fragment-preserving legacy routes.

Only public documentation and examples are staged. StarWave is never imported.
"""
import argparse
import html
import json
import os
import posixpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
from landing import publish as publish_landing
from agent_page import publish as publish_agent

PROJECT = Path(__file__).resolve().parents[1]
SECTION = re.compile(r'<section id="([^"]+)">\s*((?:<span id="[^"]+"></span>\s*)*)(<h[1-6]\b.*?</h[1-6]>)', re.S)


def sections(text):
    return [(sid, html.unescape(re.sub('<[^>]+>', '', re.sub(r'<a[^>]*class="headerlink"[^>]*>.*?</a>', '', heading))).strip())
            for sid, _, heading in SECTION.findall(text)]


def add_anchors(text, stable_anchors=None, section_numbers=None):
    counter = iter(range(10000))
    def insert(match):
        number = next(counter)
        section_number = section_numbers[number] if section_numbers else number
        stable = f' data-sw-anchor="{stable_anchors[number]}"' if stable_anchors else ''
        return (f'<section id="{match[1]}" data-sw-section="sw-section-{section_number}"{stable}>'
                f'<span id="sw-section-{section_number}" class="sw-anchor"></span>{match[2]}{match[3]}')
    return SECTION.sub(insert, text)



FWI_SECTIONS = ('fwi', 'fwi-run', 'fwi-configuration', 'fwi-loop', 'fwi-metrics', 'fwi-models', 'fwi-limits', 'fwi-wiring')
FWI_NUMBERS = (0, 4, 5, 2, 6, 7, 3, 1)

# Function subheadings merged into their propagator headings. Keep the original
# positional numbers and every published localized alias from before the merge.
USAGE_SECTIONS = ('usage', 'propagators', 'scalar', 'scalar-details',
                  'scalar-examples', 'scalar-time-sampling', 'scalar-memory',
                  'scalar-3d-example', 'scalar-notes', 'vrz', 'vrz-details',
                  'vrz-examples', 'vrz-notes', 'vrr', 'vrr-install', 'vrr-backends',
                  'vrr-physics', 'vrr-top', 'vrr-example', 'vrr-status', 'vti', 'vti-details',
                  'vti-examples', 'vti-notes', 'elastic', 'elastic-axes',
                  'elastic-returns', 'elastic-memory', 'elastic-examples',
                  'elastic-notes', 'elastic-conversions',
                  'visco-gsls', 'visco-gsls-modes', 'visco-gsls-physics',
                  'visco-gsls-gradients', 'visco-gsls-stability', 'visco-gsls-memory',
                  'visco-gsls-example', 'visco-gsls-coefficients', 'visco-gsls-provider',
                  'visco-gsls-runtime', 'visco-gsls-references', 'native-runtime',
                  'native-status', 'prepare-native', 'native-notes',
                  'native-examples', 'prepare-elastic', 'other-exports')
# New content receives new numbers even when inserted before older sections.
USAGE_NUMBERS = (0, 1, 2, 4, 5, 31, 32, 33, 6, 7, 9, 10, 11, 34, 35, 36, 37, 38, 39, 40, 12, 14, 15, 16,
                 23, 24, 25, 26, 27, 28, 29, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 17, 18, 19, 20, 21, 30, 22)
# Add Born without changing any previously published positional anchor.
BORN_SECTIONS = ('born', 'born-backends', 'born-conventions', 'born-gradients', 'born-callbacks', 'born-returns', 'born-module', 'born-forward', 'born-example', 'born-build', 'born-scope')
_born_insert = USAGE_SECTIONS.index('vrz')
USAGE_SECTIONS = USAGE_SECTIONS[:_born_insert] + BORN_SECTIONS + USAGE_SECTIONS[_born_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_born_insert] + tuple(range(52, 52 + len(BORN_SECTIONS))) + USAGE_NUMBERS[_born_insert:]
# V19 helper/reference sections: preserve all pre-existing positional anchors.
_vrr_ref_insert = USAGE_SECTIONS.index('vrr-install')
USAGE_SECTIONS = USAGE_SECTIONS[:_vrr_ref_insert] + ('vrr-reference',) + USAGE_SECTIONS[_vrr_ref_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_vrr_ref_insert] + (63,) + USAGE_NUMBERS[_vrr_ref_insert:]
V19_HELPER_SECTIONS = ('elastic-native-status', 'scalar-illumination', 'illumination-seal', 'illumination-reduce', 'illumination-close', 'precondition-gradient', 'ricker', 'backend-capabilities')
USAGE_SECTIONS += V19_HELPER_SECTIONS
USAGE_NUMBERS += tuple(range(64, 64 + len(V19_HELPER_SECTIONS)))
# V21 elastic VRR: allocate new numbers without changing existing bookmarks.
_elastic_vrr_insert = USAGE_SECTIONS.index('visco-gsls')
USAGE_SECTIONS = USAGE_SECTIONS[:_elastic_vrr_insert] + ('elastic-vrr-api', 'elastic-vrr-parameters') + USAGE_SECTIONS[_elastic_vrr_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_elastic_vrr_insert] + (72, 73) + USAGE_NUMBERS[_elastic_vrr_insert:]
# qP TTI addition: preserve every previously published positional anchor.
_tti_insert = USAGE_SECTIONS.index('elastic')
USAGE_SECTIONS = USAGE_SECTIONS[:_tti_insert] + ('tti',) + USAGE_SECTIONS[_tti_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_tti_insert] + (74,) + USAGE_NUMBERS[_tti_insert:]
# Maxwell/GPR addition: preserve every previously published positional anchor.
_gpr_insert = USAGE_SECTIONS.index('native-runtime')
USAGE_SECTIONS = USAGE_SECTIONS[:_gpr_insert] + ('gpr', 'gpr-materials', 'gpr-state', 'gpr-storage', 'gpr-callbacks', 'gpr-example', 'gpr-build', 'gpr-scope') + USAGE_SECTIONS[_gpr_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_gpr_insert] + tuple(range(75, 83)) + USAGE_NUMBERS[_gpr_insert:]
# VTI-VRR addition: preserve every previously published positional anchor.
_vti_vrr_insert = USAGE_SECTIONS.index('tti')
USAGE_SECTIONS = USAGE_SECTIONS[:_vti_vrr_insert] + ('vti-vrr', 'vti-vrr-conventions', 'vti-vrr-execution', 'vti-vrr-example') + USAGE_SECTIONS[_vti_vrr_insert:]
USAGE_NUMBERS = USAGE_NUMBERS[:_vti_vrr_insert] + tuple(range(83, 87)) + USAGE_NUMBERS[_vti_vrr_insert:]
# v10.4.0 Usage additions: reserve published numbers permanently.
USAGE_SECTIONS += ('vrr3d', 'elastic-tti', 'gsls-vr', 'gsls-fixed-q')
USAGE_NUMBERS += (87, 88, 89, 90)
def usage_section_map(locale='zh'):
    """Discover named Usage sections; existing bookmark numbers never change.

    New sections need only a normal explicit Markdown anchor, not registration
    in a Python whitelist. Use the same anchor in translated pages.
    """
    source = PROJECT / 'docs' / ('en/usage.md' if locale == 'en' else 'usage.md')
    names = ['usage'] + re.findall(r'^\(([^)]+)\)=\n#+ ', source.read_text(), re.M)
    if len(names) != len(set(names)):
        raise ValueError(f'Duplicate Usage section anchors: {locale}')
    numbers = dict(zip(USAGE_SECTIONS, USAGE_NUMBERS))
    next_number = max(numbers.values()) + 1
    for name in names:
        if name not in numbers:
            numbers[name] = next_number
            next_number += 1
    return tuple(names), tuple(numbers[name] for name in names)


MODELING_FRAGMENTS = {'modeling/vrz.md', 'modeling/vti.md'}
WAVE_SECTIONS = ('wave-propagation', 'wave-vrz', 'wave-vrz-details', 'wave-vrz-limits',
                 'wave-vti', 'wave-vti-details', 'wave-vti-limits')


RECONSTRUCTION_SECTIONS = ('reconstruction', 'reconstruction-scalar3d', 'reconstruction-state', 'reconstruction-tape',
                           'reconstruction-reverse', 'reconstruction-gradient',
                           'reconstruction-memory', 'reconstruction-scope',
                           'reconstruction-references')
RECONSTRUCTION_NUMBERS = (0, 8, 1, 2, 3, 4, 5, 6, 7)

def canonical_reconstruction_sections(text):
    """Keep all bilingual theory sections directly addressable."""
    assert len(sections(text)) == len(RECONSTRUCTION_SECTIONS), 'Reconstruction section structure changed'
    targets = iter(RECONSTRUCTION_SECTIONS)
    def replace(match):
        target = next(targets)
        aliases = dict.fromkeys([match[1], *re.findall(r'<span id="([^"]+)"', match[2])])
        spans = ''.join(f'<span id="{alias}"></span>' for alias in aliases if alias != target)
        heading = match[3].replace(f'href="#{match[1]}"', f'href="#{target}"')
        return f'<section id="{target}">{spans}{heading}'
    return SECTION.sub(replace, text)


def canonical_wave_sections(text):
    """Give the combined page stable, bilingual destinations for legacy routes."""
    assert len(sections(text)) == len(WAVE_SECTIONS), 'Wave propagation section structure changed'
    targets = iter(WAVE_SECTIONS)
    def replace(match):
        target = next(targets)
        aliases = dict.fromkeys([match[1], *re.findall(r'<span id="([^"]+)"', match[2])])
        spans = ''.join(f'<span id="{alias}"></span>' for alias in aliases if alias != target)
        heading = match[3].replace(f'href="#{match[1]}"', f'href="#{target}"')
        return f'<section id="{target}">{spans}{heading}'
    return SECTION.sub(replace, text)


def canonical_usage_sections(text, locale):
    aliases = json.loads((PROJECT / 'tools' / 'usage_anchors.json').read_text())[locale]
    names, numbers = usage_section_map(locale)
    assert len(sections(text)) == len(names), 'Give each Usage heading an explicit Markdown anchor'
    targets = iter(zip(names, numbers))
    def replace(match):
        target, number = next(targets)
        # Discard regenerated idN aliases, whose meaning can shift when headings
        # disappear. Recreate only the published aliases with stable meanings.
        spans = ''.join(f'<span id="{alias}"></span>'
                        for alias, destination in aliases.items()
                        if destination == target and alias not in {target, f'sw-section-{number}'})
        heading = match[3].replace(f'href="#{match[1]}"', f'href="#{target}"')
        return f'<section id="{target}">{spans}{heading}'
    return SECTION.sub(replace, text)


def canonical_fwi_sections(text, locale):
    """Preserve original localized and positional FWI bookmarks after expansion."""
    aliases = {'fwi-wiring': 'id1', 'fwi-loop': 'id2', 'fwi-limits': 'id3'} if locale == 'zh' else {
        'fwi': 'introduction-to-fwi', 'fwi-wiring': 'run-one-update',
        'fwi-loop': 'key-points-for-the-loop', 'fwi-limits': 'validation-limits'}
    counter = iter(FWI_SECTIONS)
    def replace(match):
        target = next(counter)
        alias = f'<span id="{aliases[target]}"></span>' if target in aliases else ''
        heading = match[3].replace(f'href="#{match[1]}"', f'href="#{target}"')
        return f'<section id="{target}">{alias}{heading}'
    return SECTION.sub(replace, text)


def add_page_toc(text, locale):
    """Keep headings in the article rather than expandable sidebar branches."""
    headings = sections(text)
    if len(headings) < 2:
        return text
    label = '本页内容' if locale == 'zh' else 'On this page'
    links = ''.join(f'<li><a href="#{html.escape(sid, quote=True)}">{html.escape(title)}</a></li>'
                    for sid, title in headings[1:])
    toc = f'<nav class="sw-page-toc" aria-label="{label}"><p><strong>{label}</strong></p><ul>{links}</ul></nav>'
    return SECTION.sub(lambda match: match[0] + toc, text, count=1)


def redirect_page(relative, mapping, *, target_relative=None, locale='zh', default_fragment=''):
    target_relative = target_relative or relative
    parent = posixpath.dirname(relative)
    targets = {lang: posixpath.relpath(lang + '/' + target_relative, parent or '.')
               for lang in ('zh', 'en')}
    target = targets[locale]
    zh = targets['zh'] + ('#' + default_fragment if default_fragment else '')
    en = targets['en'] + ('#' + default_fragment if default_fragment else '')
    title = '文档已迁移' if locale == 'zh' else 'Documentation moved'
    language = 'zh-CN' if locale == 'zh' else 'en'
    message = '请使用下方链接继续阅读。' if locale == 'zh' else 'Use the links below to continue reading.'
    # Location.replace keeps compatibility URLs out of browser history.
    return f'''<!doctype html>
<html lang="{language}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, follow">
<title>{title} · StarWave</title>
<link rel="canonical" href="{target}">
<script>
const fragments = {json.dumps(mapping, ensure_ascii=True)};
let fragment = location.hash.slice(1);
try {{ fragment = decodeURIComponent(fragment); }} catch (_) {{}}
const target = new URL({json.dumps(target)}, location.href);
target.search = location.search;
target.hash = fragments[fragment] || fragment || {json.dumps(default_fragment)};
location.replace(target.href);
</script></head><body>
<h1>{title}</h1>
<p>{message}</p>
<p><a href="{zh}" lang="zh-CN" data-sw-language="zh">中文</a> · <a href="{en}" lang="en" data-sw-language="en">Continue in English</a></p>
</body></html>'''


def build(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    # Incremental/local builds must never retain retired SLS publication files.
    for locale in ('', 'zh', 'en'):
        # MyST copies linked Python/notebook files into hashed download paths.
        # Recreate generated copy directories so removed pages cannot leave data.
        for generated in ('_downloads', '_images'):
            copies = destination / locale / generated
            if copies.exists():
                shutil.rmtree(copies)
        retired_page = destination / locale / 'examples/visco-sls.html'
        if retired_page.exists():
            retired_page.unlink()
        retired_assets = destination / locale / '_static/sls'
        if retired_assets.exists():
            shutil.rmtree(retired_assets)
    stage = PROJECT / '_build' / 'source'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copytree(PROJECT / 'examples', stage / 'examples')
    source_paths = {}
    for locale, source in [('zh', PROJECT / 'docs'), ('en', PROJECT / 'docs' / 'en')]:
        source_paths[locale] = sorted(p.relative_to(source) for p in source.rglob('*.md')
                                      if 'en' not in p.relative_to(source).parts)
        for relative in source_paths[locale]:
            target = stage / locale / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target)
        # Keep these files available to MyST include, but publish their content
        # only once, in Wave propagation. Old URLs are emitted as redirects.
        source_paths[locale] = [p for p in source_paths[locale] if p.as_posix() not in MODELING_FRAGMENTS]
        shutil.copytree(PROJECT / 'docs' / '_static', stage / locale / '_static')
        env = dict(os.environ, STARWAVE_DOCS_LANGUAGE=locale)
        subprocess.run([sys.executable, '-m', 'sphinx', '-n', '-W', '--keep-going', '-E',
                        '-b', 'html', '-c', str(PROJECT / 'docs'), '-d',
                        str(PROJECT / '_build' / 'doctrees' / locale),
                        str(stage / locale), str(destination / locale)], env=env, check=True)
    assert source_paths['zh'] == source_paths['en'], 'Translated page coverage differs'
    legacy = json.loads((PROJECT / 'tools' / 'legacy_anchors.json').read_text())
    pages = {path.with_suffix('.html').as_posix() for path in source_paths['zh']} | {'genindex.html', 'search.html'}
    home_fragments = {}
    for relative in sorted(pages):
        path = destination / 'zh' / relative
        other = destination / 'en' / relative
        if not other.is_file():
            raise ValueError(f'Missing English counterpart: {relative}')
        texts = [path.read_text(encoding='utf-8'), other.read_text(encoding='utf-8')]
        if relative == 'inversion/fwi.html':
            texts = [canonical_fwi_sections(text, locale) for text, locale in zip(texts, ('zh', 'en'))]
        if relative == 'usage.html':
            texts = [canonical_usage_sections(text, locale) for text, locale in zip(texts, ('zh', 'en'))]
        if relative == 'modeling/wave-propagation.html':
            texts = [canonical_wave_sections(text) for text in texts]
        if relative == 'modeling/reconstruction.html':
            texts = [canonical_reconstruction_sections(text) for text in texts]
        pairs = [sections(text) for text in texts]
        assert len(pairs[0]) == len(pairs[1]), f'Heading parity differs: {relative}'
        mapping = {}
        for entry in legacy.get(relative, []):
            if 'target' in entry:
                assert int(entry['target'].rsplit('-', 1)[1]) < len(pairs[0])
                mapping[entry['id']] = entry['target']
                continue
            matches = [i for i, (_, title) in enumerate(pairs[0]) if title == entry['title']]
            if len(matches) != 1:
                raise ValueError(f"Legacy heading missing/ambiguous: {relative} {entry['title']}")
            number = FWI_NUMBERS[matches[0]] if relative == 'inversion/fwi.html' else matches[0]
            mapping[entry['id']] = f'sw-section-{number}'
        if relative == 'index.html':
            home_fragments = dict(mapping)
            home_fragments.update({sid: sid for sid, _ in pairs[0]})
            home_fragments.update({alias: sid for sid, spans, _ in SECTION.findall(texts[0])
                                   for alias in re.findall(r'<span id="([^"]+)"', spans)})
            home_fragments.update({f'sw-section-{i}': f'sw-section-{i}' for i in range(len(pairs[0]))})
        texts[0] = texts[0].replace('aria-label="Main"', 'aria-label="主导航"')
        if relative not in {'usage.html', 'index.html'}:
            texts = [add_page_toc(text, locale) for text, locale in zip(texts, ('zh', 'en'))]
        stable = None
        if relative == 'usage.html':
            stable, usage_numbers = usage_section_map('zh')
            assert usage_section_map('en') == (stable, usage_numbers), 'Translated Usage anchors/order differ'
            assert len(stable) == len(pairs[0]), 'Usage anchors must cover every section'
        numbers = usage_numbers if relative == 'usage.html' else None
        if relative == 'inversion/fwi.html':
            numbers = FWI_NUMBERS
            stable = FWI_SECTIONS
        if relative == 'modeling/wave-propagation.html':
            stable = WAVE_SECTIONS
        if relative == 'modeling/reconstruction.html':
            stable = RECONSTRUCTION_SECTIONS
            numbers = RECONSTRUCTION_NUMBERS
        # Build local navigation from canonical IDs, not Sphinx's temporary
        # localized heading slugs. This also includes future headings naturally.
        outlined = []
        for text in texts:
            items = []
            for sid, _, heading in SECTION.findall(text):
                if not heading.startswith('<h2'):
                    continue
                label = re.sub(r'<a[^>]*class="headerlink"[^>]*>.*?</a>', '', heading)
                label = html.unescape(re.sub('<[^>]+>', '', label)).strip()
                items.append(f'<li><a href="#{html.escape(sid, quote=True)}">{html.escape(label)}</a></li>')
            outlined.append(text.replace('<!-- sw-canonical-outline -->', '<ul class="sw-outline-items">' + ''.join(items) + '</ul>'))
        rendered = [add_anchors(text, stable, numbers) for text in outlined]
        if relative.startswith('examples/'):
            rendered = [text.replace('<section id=', '<section class="sw-example-page" id=', 1) for text in rendered]
        path.write_text(rendered[0], encoding='utf-8')
        other.write_text(rendered[1], encoding='utf-8')
        old = destination / relative
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(redirect_page(relative, mapping), encoding='utf-8')
    api_redirects = json.loads((PROJECT / 'tools' / 'api_redirects.json').read_text())
    for source, routes in api_redirects.items():
        for relative, route in routes.items():
            relative = relative if source == 'root' else source + '/' + relative
            old = destination / relative
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_text(redirect_page(relative, route['fragments'], target_relative=route.get('target_page', 'usage.html'),
                                         locale='zh' if source == 'root' else source,
                                         default_fragment=route['default']), encoding='utf-8')
    modeling_redirects = json.loads((PROJECT / 'tools' / 'modeling_redirects.json').read_text())
    for source, routes in modeling_redirects.items():
        for relative, route in routes.items():
            relative = relative if source == 'root' else source + '/' + relative
            old = destination / relative
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_text(redirect_page(relative, route['fragments'],
                                         target_relative='modeling/wave-propagation.html',
                                         locale='zh' if source == 'root' else source,
                                         default_fragment=route['default']), encoding='utf-8')
    publish_landing(destination, home_fragments)
    publish_agent(destination)
    (destination / '.nojekyll').touch()
    print(f'Built {len(source_paths["zh"])} pages per language with independent search indexes and legacy routes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / '_build' / 'html')
    build(parser.parse_args().output)
