"""Browser regression checks for the built bilingual site (no GPU required)."""
import argparse
import hashlib
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qsl, quote, unquote, urlsplit
from playwright.sync_api import sync_playwright
from check_agent_gallery import run as check_agent_gallery

PROJECT = Path(__file__).resolve().parents[1]
GPR_SECTIONS = ('gpr', 'gpr-materials', 'gpr-state', 'gpr-storage', 'gpr-callbacks', 'gpr-example', 'gpr-build', 'gpr-scope')
BORN_SECTIONS = ('born', 'born-backends', 'born-conventions', 'born-gradients', 'born-callbacks', 'born-returns', 'born-module', 'born-forward', 'born-example', 'born-build', 'born-scope')
ELASTIC_SECTIONS = ('elastic', 'elastic-axes', 'elastic-returns', 'elastic-memory',
                    'elastic-examples', 'elastic-notes', 'elastic-conversions', 'elastic-vrr-api', 'elastic-vrr-parameters')
VRR_SECTIONS = ('vrr', 'vrr-reference', 'vrr-install', 'vrr-backends', 'vrr-physics', 'vrr-top', 'vrr-example', 'vrr-status')
GSLS_SECTIONS = ('visco-gsls', 'visco-gsls-modes', 'visco-gsls-physics',
                 'visco-gsls-gradients', 'visco-gsls-stability', 'visco-gsls-memory',
                 'visco-gsls-example', 'visco-gsls-coefficients', 'visco-gsls-provider',
                 'visco-gsls-runtime', 'visco-gsls-references')
V19_HELPER_SECTIONS = ('elastic-native-status', 'scalar-illumination', 'illumination-seal',
                       'illumination-reduce', 'illumination-close', 'precondition-gradient',
                       'ricker', 'backend-capabilities')
RECONSTRUCTION_SECTIONS = ('reconstruction', 'reconstruction-scalar3d', 'reconstruction-state',
                           'reconstruction-tape', 'reconstruction-reverse',
                           'reconstruction-gradient', 'reconstruction-memory',
                           'reconstruction-scope', 'reconstruction-references')
RECONSTRUCTION_FIGURES = ('flow', 'domain', 'timeline', 'memory')
CHAPTERS = {
    'about', 'presentation', 'installation', 'docker', 'wsl', 'quickstart', 'modeling/conventions',
    'modeling/scalar', 'modeling/gradient', 'modeling/acquisition', 'modeling/wave-propagation',
    'modeling/reconstruction', 'inversion/fwi',
    'inversion/dataparallel', 'inversion/inr', 'usage', 'pytorch-backend', 'faq',
    'release-notes', 'status', 'examples/index', 'examples/enclosed',
    'examples/surface', 'examples/layered', 'examples/reproduce', 'examples/wavefield-snapshots',
}


def documented_api_names(page, base, locale):
    response = page.request.get(base + locale + '/usage.html')
    assert response.ok, (locale, response.status)
    names = re.findall(r'<dt[^>]*id="starwave\.([^"<>]+)"', response.text())
    assert names and len(names) == len(set(names)), (locale, names)
    return names


def wait_for_native_condition(locator, expression, description, timeout=30):
    """Poll from Python: page animation callbacks can stop with JavaScript off."""
    deadline = time.monotonic() + timeout
    while True:
        satisfied = locator.evaluate(expression)
        remaining = deadline - time.monotonic()
        if satisfied or remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    assert satisfied, f'Timed out after {timeout}s: {description}'


def open_mobile_menu(page):
    if page.viewport_size['width'] <= 768 and not page.locator('.wy-nav-side').evaluate("e => e.classList.contains('shift')"):
        page.locator('[data-sw-mobile-menu]').click()
        page.wait_for_function("document.querySelector('[data-sw-mobile-menu]').getAttribute('aria-expanded') === 'true'")


def close_mobile_menu(page):
    if page.viewport_size['width'] <= 768 and page.locator('.wy-nav-side').evaluate("e => e.classList.contains('shift')"):
        page.locator('[data-sw-mobile-menu]').click()
        page.wait_for_function("document.querySelector('[data-sw-mobile-menu]').getAttribute('aria-expanded') === 'false'")


def check_navigation(page, locale, relative):
    assert page.locator('[data-sw-language]').count() == 2, relative
    nav = page.locator('.wy-menu-vertical')
    assert nav.locator('li ul').count() == 0, f'Nested sidebar: {relative}'
    assert nav.locator('.toctree-expand').count() == 0, f'Expandable sidebar: {relative}'
    links = nav.locator('a').evaluate_all('(items) => items.map(a => ({href:a.href, text:a.textContent.trim()}))')
    paths = {urlsplit(link['href']).path for link in links}
    expected = {f'/{locale}/{chapter}.html' for chapter in CHAPTERS}
    assert expected <= paths, f'Missing chapters on {relative}: {expected - paths}'
    assert not any(path.endswith(('/visco-sls.html', '/examples/visco-sls.html', '/vrr.html', '/visco-gsls.html')) for path in paths), relative
    assert not any('/api/' in path or path.endswith(('/modeling/vrz.html', '/modeling/vti.html')) for path in paths), relative
    wave_links = [link for link in links if urlsplit(link['href']).path == f'/{locale}/modeling/wave-propagation.html']
    assert len(wave_links) == 1 and wave_links[0]['text'] == ('波传播' if locale == 'zh' else 'Wave propagation'), (relative, wave_links)
    reconstruction_links = [link for link in links if urlsplit(link['href']).path == f'/{locale}/modeling/reconstruction.html']
    assert len(reconstruction_links) == 1 and reconstruction_links[0]['text'] == ('波场反传重建' if locale == 'zh' else 'Reconstruction'), (relative, reconstruction_links)
    reconstruction_group = nav.locator('a').filter(has_text=re.compile(r'^(波场反传重建|Reconstruction)$')).evaluate("""e => {
        const list = e.closest('ul');
        return list?.previousElementSibling?.textContent.trim();
    }""")
    assert reconstruction_group == ('正演模拟' if locale == 'zh' else 'Forward Modeling'), (relative, reconstruction_group)
    captions = nav.locator('.caption-text').all_text_contents()
    assert ('正演模拟' if locale == 'zh' else 'Forward Modeling') in captions, (relative, captions)
    assert next(link['text'] for link in links if urlsplit(link['href']).path == f'/{locale}/wsl.html') == 'WSL'
    usage = [link for link in links if urlsplit(link['href']).path == f'/{locale}/usage.html']
    assert len(usage) == 1 and usage[0]['text'] == 'Usage', usage
    assert all(not urlsplit(link['href']).fragment for link in links), relative
    # Chapter labels stay readable on one line at the existing sidebar size.
    assert nav.locator('a').evaluate_all("""items => items.every(a => {
        const range = document.createRange(); range.selectNodeContents(a);
        const rows = Array.from(range.getClientRects()).filter(r => r.width && r.height);
        return new Set(rows.map(r => Math.round(r.top))).size <= 1 && a.scrollWidth <= a.clientWidth;
    })"""), f'Wrapped or clipped sidebar label: {relative}'
    search = page.locator('#rtd-search-form input[name="q"]')
    assert search.count() == 1, relative
    assert search.get_attribute('placeholder') == ('搜索文档' if locale == 'zh' else 'Search docs'), relative
    submit = page.locator('#rtd-search-form button[type="submit"]')
    assert submit.count() == 1 and submit.get_attribute('aria-label'), relative
    input_box, button_box = search.bounding_box(), submit.bounding_box()
    if input_box and button_box:
        assert input_box['x'] <= button_box['x'] < input_box['x'] + input_box['width'] / 2, relative
        assert button_box['width'] >= 40 and button_box['height'] >= 40, relative
        assert abs(button_box['y'] + button_box['height'] / 2 - input_box['y'] - input_box['height'] / 2) <= 1, (relative, input_box, button_box)
        svg_box = submit.locator('svg').bounding_box()
        assert svg_box and abs(svg_box['y'] + svg_box['height'] / 2 - input_box['y'] - input_box['height'] / 2) <= 1, (relative, svg_box)
        assert button_box['x'] + button_box['width'] <= input_box['x'] + input_box['width'], relative
    label = search.evaluate("e => e.getAttribute('aria-label') || Array.from(e.labels || []).map(l => l.textContent).join(' ')")
    assert label and (re.search(r'[\u4e00-\u9fff]', label) if locale == 'zh' else 'search' in label.lower()), (relative, label)
    if page.viewport_size['width'] > 768:
        assert search.is_visible(), relative
        box = search.bounding_box()
        sidebar = page.locator('.wy-nav-side').bounding_box()
        assert 0 <= box['y'] < 400 and box['y'] + box['height'] <= page.viewport_size['height'], box
        assert box['width'] >= 150 and box['height'] >= 32, box
        assert sidebar['x'] <= box['x'] < sidebar['x'] + sidebar['width'], box



def check_vrr(page, base, output):
    """VRR is a Usage function directly after VRZ, with independent namespace."""
    original_viewport = page.viewport_size.copy()
    for locale in ('zh', 'en'):
        other = 'en' if locale == 'zh' else 'zh'
        for width in (1440, 390, 320):
            page.set_viewport_size({'width': width, 'height': 1000})
            page.goto(base + locale + '/usage.html?from=vrr-check#vrr')
            main = page.locator('[role="main"]')
            assert main.locator('#vrr > h2').inner_text().startswith('VRR Function')
            assert main.locator('[id="starwave.vrr"]').count() == 1
            assert main.locator('#vrr').evaluate("e => e.previousElementSibling.id") == 'vrz'
            assert main.locator('#vrr').evaluate("e => e.nextElementSibling.id") == 'vrr3d'
            assert main.locator('#vrr3d').evaluate("e => e.nextElementSibling.id") == 'vti'
            assert main.locator('[id="vrr-api"]').count() == 1
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (locale, width)
            page.screenshot(path=str(output / f'{locale}-vrr-api-{width}.png'))
            open_mobile_menu(page)
            check_navigation(page, locale, 'usage.html#vrr')
            page.locator(f'[data-sw-language="{other}"]').click()
            assert urlsplit(page.url).path == f'/{other}/usage.html'
            assert urlsplit(page.url).query == 'from=vrr-check'
            assert unquote(urlsplit(page.url).fragment) == 'vrr'
            assert page.locator('[id="starwave.vrr"]').count() == 1
            close_mobile_menu(page)
        page.set_viewport_size({'width': 1440, 'height': 1000})
        page.goto(base + locale + '/usage.html')
        page.locator('.sw-page-toc a[href="#vrr"]').click()
        assert urlsplit(page.url).path == f'/{locale}/usage.html'
        assert urlsplit(page.url).fragment == 'vrr'
    page.set_viewport_size(original_viewport)


def check_born(page, base, output):
    """Born stays between Scalar and VRZ with independent public API anchors."""
    original_viewport = page.viewport_size
    for width in (1440, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        for locale in ('en', 'zh'):
            other = 'zh' if locale == 'en' else 'en'
            page.goto(base + locale + '/usage.html?from=born-check#born')
            main = page.locator('[role="main"]')
            assert main.locator('#born > h2').inner_text().startswith('Born Function')
            assert main.locator('#born').evaluate('e => e.previousElementSibling.id') == 'scalar'
            assert main.locator('#born').evaluate('e => e.nextElementSibling.id') == 'vrz'
            for name in ('scalar_born', 'ScalarBorn', 'ScalarBorn.forward'):
                assert main.locator(f'[id="starwave.{name}"]').count() == 1
            check_navigation(page, locale, 'usage.html#born')
            open_mobile_menu(page)
            page.locator(f'[data-sw-language="{other}"]').click()
            assert urlsplit(page.url).path == f'/{other}/usage.html'
            assert urlsplit(page.url).query == 'from=born-check'
            assert unquote(urlsplit(page.url).fragment) == 'born'
            page.locator('[id="starwave.scalar_born"]').evaluate("e => e.scrollIntoView({block: 'start'})")
            page.screenshot(path=str(output / f'{other}-born-api-{width}.png'))
    page.set_viewport_size(original_viewport)


def check_usage(page, locale, output):
    main = page.locator('[role="main"]')
    headings = main.locator('h1').evaluate_all("items => items.map(e => e.cloneNode(true)).map(e => {e.querySelectorAll('.headerlink').forEach(a => a.remove()); return e.textContent.trim();})")
    assert headings == ['Usage'], headings
    ids = main.locator('[id]').evaluate_all('(items) => items.map(e => e.id)')
    assert len(ids) == len(set(ids)), f'Duplicate Usage IDs: {locale}'
    page.evaluate('document.fonts.ready')
    title = main.locator('#usage > h1').evaluate("e => ({size:parseFloat(getComputedStyle(e).fontSize),font:getComputedStyle(e).fontFamily,weight:getComputedStyle(e).fontWeight})")
    assert abs(title['size'] - 40.8) < .01 and 'Georgia' in title['font'] and title['weight'] == '400', title
    for heading in main.locator('section > h2').all():
        assert heading.inner_text().strip(), locale
        # Chinese and new headings may inherit different, valid font families.
        assert heading.is_visible(), (locale, heading.inner_text())
        assert heading.evaluate('e => e.getBoundingClientRect().width > 0 && e.getBoundingClientRect().height > 0'), locale
    assert not main.locator('h3').evaluate_all("items => items.some(e => ['Function', '函数'].includes(e.firstChild.textContent.trim()))")
    overview = main.locator('#propagators')
    for link in overview.locator('a.reference.internal').all():
        target = unquote(link.get_attribute('href').lstrip('#'))
        assert target in ids, (locale, target)
    overview_rows = overview.locator('p').evaluate_all("""items => items.map(p => {
        const prose = getComputedStyle(p);
        return {size: prose.fontSize, line: prose.lineHeight,
                codes: Array.from(p.querySelectorAll('a, code, code span')).map(e => {
                    const s = getComputedStyle(e);
                    return {text:e.textContent, size:s.fontSize, line:s.lineHeight, vertical:s.verticalAlign};
                })};
    })""")
    assert overview_rows, f'Empty propagator overview: {locale}'
    assert len({row['line'] for row in overview_rows}) == 1, (locale, overview_rows)
    assert all(row['size'] == '17px' and all(code['size'] == row['size'] and code['line'] == row['line'] and code['vertical'] == 'baseline' for code in row['codes']) for row in overview_rows), (locale, overview_rows)
    if locale == 'en':
        dimensions = overview.locator('code.literal').filter(has_text=re.compile(r'^(?:1D/)?2D(?:/3D)?$'))
        # Inspect the rendered font metrics: dimension numerals must have lining
        # figures rather than a descending old-style 3 beside the uppercase D.
        metrics = dimensions.first.evaluate("""e => {
            const s = getComputedStyle(e), ctx = document.createElement('canvas').getContext('2d');
            ctx.font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
            return {font:s.fontFamily, variant:s.fontVariantNumeric,
                    glyphs:Array.from('23D').map(c => { const m=ctx.measureText(c);
                        return {ascent:m.actualBoundingBoxAscent, descent:m.actualBoundingBoxDescent}; })};
        }""")
        assert 'monospace' in metrics['font'] and metrics['variant'] == 'lining-nums', metrics
        assert max(g['ascent'] for g in metrics['glyphs']) - min(g['ascent'] for g in metrics['glyphs']) <= 2, metrics
        assert all(g['descent'] <= 1 for g in metrics['glyphs']), metrics
    signatures = main.locator('dt.sig[id^="starwave."]')
    for signature in signatures.all():
        # Sphinx's rendered parameter names, not a registered parameter count.
        names = signature.locator('.sig-param').evaluate_all("""items => items
            .map(e => e.querySelector('.n')?.textContent?.trim()).filter(Boolean)""")
        fields = signature.locator('..').locator(':scope > dd > dl.field-list').first
        if names:
            assert fields.count() == 1, (locale, signature.get_attribute('id'), 'missing parameter fields')
            described = fields.locator(':scope > dd').first.locator('p').evaluate_all("items => items.map(p => p.querySelector('strong')?.textContent).filter(Boolean)")
            # Aliases may link to another API's parameter documentation.
            if described:
                assert described == names, (locale, signature.get_attribute('id'), names, described)
    for signature in main.locator('dt.sig[id^="starwave."], dt.sig[id="starwave.vrr"]').all():
        style = signature.evaluate("e => { const s = getComputedStyle(e); return {font:s.fontFamily,size:parseFloat(s.fontSize),line:parseFloat(s.lineHeight),border:s.borderTopWidth,bg:s.backgroundColor}; }")
        assert 'Consolas' in style['font'] and 'monospace' in style['font'] and style['size'] == 17, style
        assert style['border'] == '1px' and style['bg'] == 'rgb(244, 248, 250)', style
        assert signature.locator('.sig-param').evaluate_all("items => items.every(e => getComputedStyle(e).fontStyle === 'normal')")
        assert abs(signature.locator('.sig-name').evaluate('e => parseFloat(getComputedStyle(e).fontSize)') - 18.7) < .1
    assert main.locator('code.literal').first.evaluate('e => getComputedStyle(e).borderTopWidth') == '0px'
    if locale == 'en':
        assert 'Georgia' in main.locator('#usage').evaluate('e => getComputedStyle(e).fontFamily')
    else:
        assert page.evaluate('document.fonts.check(\'400 17px "StarWave Home Sans"\', "参数")')
    definitions = signatures.evaluate_all('(items) => items.map(e => e.id)')
    assert definitions and len(definitions) == len(set(definitions)), (locale, definitions)
    for section in main.locator('section[data-sw-anchor]').all():
        assert section.get_attribute('data-sw-anchor') == section.get_attribute('id'), locale
        assert section.locator(':scope > h1, :scope > h2, :scope > h3, :scope > h4, :scope > h5, :scope > h6').count() == 1, locale
    # Every API signature must fit narrow screens; additions are included automatically.
    for signature in signatures.all():
        assert signature.evaluate('e => e.scrollWidth <= e.clientWidth + 1'), (locale, signature.get_attribute('id'), page.viewport_size)
    toc = page.locator('.sw-page-toc')
    assert toc.count() == 1 and toc.is_visible(), locale
    assert toc.evaluate("e => ['Top', 'Right', 'Bottom', 'Left'].every(side => parseFloat(getComputedStyle(e)['border' + side + 'Width']) > 0)"), locale
    toc_links = toc.locator('a').evaluate_all('(items) => items.map(a => a.getAttribute("href"))')
    assert toc_links and all(link.startswith('#') for link in toc_links), toc_links
    assert len(toc_links) == len(set(toc_links)), (locale, toc_links)
    assert all(unquote(link[1:]) in ids for link in toc_links), toc_links
    assert toc.evaluate("e => Boolean(e.compareDocumentPosition(document.getElementById('starwave.scalar')) & Node.DOCUMENT_POSITION_FOLLOWING)"), locale
    width = page.viewport_size['width']
    page.evaluate('window.scrollTo(0, 0)')
    page.screenshot(path=str(output / f'{locale}-usage-top-{width}.png'))
    overview.locator('h2').evaluate("e => e.scrollIntoView({block: 'start'})")
    page.screenshot(path=str(output / f'{locale}-usage-overview-{width}.png'))
    for link in toc_links:
        name = unquote(link[1:])
        heading = main.locator(f'[id="{name}"] > h2')
        if heading.count():
            heading.evaluate("e => e.scrollIntoView({block: 'start'})")
            page.screenshot(path=str(output / f'{locale}-usage-{name}-heading-{width}.png'))
    main.locator('[id="starwave.scalar"]').evaluate("e => e.scrollIntoView({block: 'start'})")
    page.screenshot(path=str(output / f'{locale}-usage-scalar-signature-{width}.png'))
    # A focused viewport capture makes the actual parameter fields reviewable,
    # rather than shrinking the entire long Usage page into one image.
    fields = page.locator('[id="starwave.scalar"]').locator('..').locator('dl.field-list').first
    text = fields.inner_text()
    assert ('参数' if locale == 'zh' else 'Parameters') in text, locale
    assert ('必填' if locale == 'zh' else 'Required') in text, locale
    assert 'source_amplitudes' in text, locale
    fields.evaluate("e => e.scrollIntoView({block: 'start'})")
    page.screenshot(path=str(output / f'{locale}-usage-scalar-fields-{width}.png'))
    for fullname in definitions:
        signature = main.locator(f'[id="{fullname}"]')
        signature.evaluate("e => e.scrollIntoView({block: 'start'})")
        name = fullname.removeprefix('starwave.')
        page.screenshot(path=str(output / f'{locale}-usage-{name}-signature-{width}.png'))
        fields = signature.locator('..').locator('dl.field-list').first
        if fields.count():
            fields.evaluate("e => e.scrollIntoView({block: 'start'})")
            page.screenshot(path=str(output / f'{locale}-usage-{name}-fields-{width}.png'))
    # Exercise a real local TOC click, not only direct fragment navigation.
    toc.locator('a[href="#scalar"]').click()
    assert urlsplit(page.url).fragment == 'scalar'
    assert page.locator('[id="scalar"]').count() == 1
    for target in [unquote(link[1:]) for link in toc_links]:
        toc.locator(f'a[href="#{target}"]').click()
        assert urlsplit(page.url).fragment == target, (locale, target)
        assert main.locator(f'[id="{target}"]').count() == 1, (locale, target)



def check_heading_language_switches(page, base):
    for locale in ('en', 'zh'):
        other = 'zh' if locale == 'en' else 'en'
        page.goto(base + locale + '/usage.html')
        sections = page.locator('[role="main"] section[data-sw-anchor]').evaluate_all("""items => items.map(section => {
            const heading = Array.from(section.children).find(e => /^H[1-6]$/.test(e.tagName));
            return {id: section.id, stable: section.dataset.swAnchor,
                    permalink: heading?.querySelector('.headerlink')?.getAttribute('href')};
        })""")
        stable_names = [section['stable'] for section in sections]
        assert stable_names and len(stable_names) == len(set(stable_names)), (locale, stable_names)
        for section in sections:
            assert section['permalink'] == '#' + section['id'], (locale, section)
            query = 'q=illumination&from=heading'
            page.goto(base + locale + '/usage.html?' + query + section['permalink'])
            assert page.locator(f'[id="{section["id"]}"]').count() == 1, (locale, section)
            open_mobile_menu(page)
            page.locator(f'[data-sw-language="{other}"]').click()
            destination = urlsplit(page.url)
            assert destination.path == f'/{other}/usage.html', (locale, section, page.url)
            assert unquote(destination.fragment) == section['stable'], (locale, section, page.url)
            assert destination.query == query, (locale, section, page.url)
            target = page.locator(f'[id="{section["stable"]}"]')
            # The URL can commit before the destination document is fully parsed.
            target.wait_for(state='attached')
            assert target.count() == 1, (locale, section, page.url, target.count())

        # Old autogenerated/localized/positional aliases still refer to the same
        # content after combining each pair of propagator/function headings.
        aliases = json.loads((PROJECT / 'tools' / 'usage_anchors.json').read_text())[locale]
        for alias, target in aliases.items():
            page.goto(base + locale + '/usage.html?from=old-heading#' + quote(alias))
            assert page.locator(f'[id="{alias}"]').evaluate('e => e.closest("section[data-sw-anchor]").dataset.swAnchor') == target
            open_mobile_menu(page)
            page.locator(f'[data-sw-language="{other}"]').click()
            assert urlsplit(page.url).path == f'/{other}/usage.html'
            assert unquote(urlsplit(page.url).fragment) == target
            assert urlsplit(page.url).query == 'from=old-heading'

    # Ordinary chapters retain their positional, cross-language section aliases.
    page.goto(base + 'en/installation.html?from=chapter#runtime-requirements')
    runtime_section = page.locator('#runtime-requirements').evaluate(
        'e => e.closest("section[data-sw-section]").dataset.swSection')
    assert runtime_section == 'sw-section-3'  # V19 source/native sections precede the published wheel channel.
    open_mobile_menu(page)
    page.locator('[data-sw-language="zh"]').click()
    assert urlsplit(page.url).path == '/zh/installation.html'
    assert urlsplit(page.url).fragment == runtime_section
    assert urlsplit(page.url).query == 'from=chapter'
    page.locator('#' + runtime_section).wait_for(state='attached')
    assert page.locator('#' + runtime_section).count() == 1
    assert page.locator('#runtime-requirements').evaluate(
        'e => e.closest("section[data-sw-section]").dataset.swSection') == runtime_section
    open_mobile_menu(page)
    page.locator('[data-sw-language="en"]').click()
    assert urlsplit(page.url).path == '/en/installation.html'
    assert urlsplit(page.url).fragment == runtime_section
    assert page.locator('#runtime-requirements').evaluate(
        'e => e.closest("section[data-sw-section]").dataset.swSection') == runtime_section


def check_redirects(page, base):
    suites = (('api_redirects.json', 'usage.html'),
              ('modeling_redirects.json', 'modeling/wave-propagation.html'))
    for filename, target_relative in suites:
        redirects = json.loads((PROJECT / 'tools' / filename).read_text())
        for source_locale in ('root', 'zh', 'en'):
            locale = 'zh' if source_locale == 'root' else source_locale
            prefix = '' if source_locale == 'root' else source_locale + '/'
            for relative, spec in redirects[source_locale].items():
                target_relative = spec.get('target_page', 'usage.html' if filename == 'api_redirects.json' else 'modeling/wave-propagation.html')
                source_path = prefix + relative
                fragments = {'': spec['default']} | spec['fragments']
                for old, target in fragments.items():
                    query = 'q=source%20amplitudes&from=legacy'
                    source = base + source_path + '?' + query + ('#' + quote(old) if old else '')
                    documents = []

                    def record(request):
                        if request.is_navigation_request() and request.frame == page.main_frame:
                            documents.append(urlsplit(request.url).path)

                    page.on('request', record)
                    try:
                        page.goto(source, wait_until='load')
                        page.wait_for_url(lambda url: urlsplit(str(url)).path == f'/{locale}/{target_relative}', wait_until='load')
                        parsed = urlsplit(page.url)
                        # Sphinx may normalize a query space from %20 to + on load.
                        assert parse_qsl(parsed.query, keep_blank_values=True) == parse_qsl(query, keep_blank_values=True), (source, page.url)
                        assert unquote(parsed.fragment) == target, (source, page.url, target)
                        assert documents == ['/' + source_path, f'/{locale}/{target_relative}'], (source, documents)
                        assert page.locator(f'[id="{target}"]').count() == 1, (source, target)
                    finally:
                        page.remove_listener('request', record)




def check_homepage(page, base, locale, output):
    page.goto(base + locale + '/index.html', wait_until='networkidle')
    page.evaluate('document.fonts.ready')
    if locale == 'zh':
        assert page.evaluate('document.fonts.check(\'400 16px "StarWave Home Sans"\', "波")')
        assert page.evaluate('document.fonts.check(\'700 16px "StarWave Home Sans"\', "波")')
        fonts = page.evaluate('Array.from(document.fonts).filter(f => f.family.includes("StarWave Home Sans")).map(f => f.status)')
        assert fonts == ['loaded', 'loaded'], fonts
    main = page.locator('[role="main"]')
    assert main.locator('h1').count() == 1
    assert main.locator('table, .sw-api-overview, .important').count() == 0
    assert main.locator('.toctree-wrapper a').count() == 0
    logo = main.locator('.sw-home-logo')
    assert logo.count() == 1 and logo.get_attribute('alt') == 'StarWave'
    assert logo.evaluate('e => e.complete && e.naturalWidth === 950 && e.naturalHeight === 645')
    box = logo.bounding_box()
    assert box and 140 <= box['width'] <= 240, box
    assert abs(box['width'] / box['height'] - 950 / 645) < .01, box
    sidebar_logo = page.locator('.sw-sidebar-brand img')
    assert sidebar_logo.evaluate('e => e.complete && e.naturalWidth === 512')
    assert page.locator('link[rel="shortcut icon"]').get_attribute('href').endswith('starwave-favicon.png')
    capabilities = main.locator('.sw-home-capabilities > div')
    assert capabilities.count() == 3
    assert main.locator('.sw-capability-icon').count() == 3
    assert main.locator('.sw-tutorial-icon').count() == 3
    assert main.locator('.sw-home-footnote, .sw-home-number').count() == 0
    assert main.locator('.sw-home-next p').count() == 1 and main.locator('.sw-home-next a').count() == 3
    assert main.locator('.sw-home-next a[href="wsl.html"]').inner_text() == 'Windows / WSL →'
    assert all(size >= 16 for size in main.locator('.sw-home-capabilities p, .sw-home-capabilities a, .sw-path-copy strong, .sw-path-copy > span, .sw-home-next p, .sw-home-next a').evaluate_all('items => items.map(e => parseFloat(getComputedStyle(e).fontSize))'))
    assert main.locator('.sw-home-code pre').count() == 1
    assert 'loss.backward()' in main.locator('.sw-home-code').inner_text()
    assert main.locator('.sw-home-paths a').count() == 3
    actions = main.locator('.sw-home-actions a')
    assert actions.evaluate_all("items => items.map(e => e.getAttribute('href'))") == ['installation.html', 'quickstart.html', 'usage.html']
    for button in main.locator('.sw-button').all():
        assert button.bounding_box()['height'] >= 44
    typography = main.locator('.sw-home-lead, .sw-home-hero h2, .sw-home-capabilities h3').evaluate_all("items => items.map(e => getComputedStyle(e).fontFamily)")
    if locale == 'zh':
        assert len(set(typography)) == 1 and 'sans-serif' in typography[0], typography
    else:
        body_font = main.locator('.sw-home-lead').evaluate('e => getComputedStyle(e).fontFamily')
        heading_font = main.locator('.sw-home-hero h2').evaluate('e => getComputedStyle(e).fontFamily')
        feature_font = main.locator('.sw-home-capabilities h3').first.evaluate('e => getComputedStyle(e).fontFamily')
        assert 'Georgia' in body_font and feature_font == body_font, (body_font, feature_font)
        assert 'sans-serif' in heading_font and 'Georgia' not in heading_font, heading_font
        assert 'monospace' in main.locator('.sw-home-code pre').evaluate('e => getComputedStyle(e).fontFamily')
    assert main.locator('.sw-home-hero h2').inner_text() == ('波动物理，\n自动微分。' if locale == 'zh' else 'Wave Physics.\nAutomatic Differentiation.')
    assert main.locator('.sw-home-hero').evaluate("e => getComputedStyle(e).animationName === 'none'")
    if page.viewport_size['width'] <= 600 or 769 <= page.viewport_size['width'] <= 1024:
        tops = capabilities.evaluate_all('items => items.map(e => e.getBoundingClientRect().top)')
        assert tops == sorted(set(tops)), tops
    else:
        tops = capabilities.evaluate_all('items => items.map(e => e.getBoundingClientRect().top)')
        assert max(tops) - min(tops) <= 1, tops
    # Verify contrast for the custom homepage's solid text/background pairs.
    assert page.evaluate("""() => {
        function linear(v) { v /= 255; return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }
        function luminance(s) { const c = s.match(/[0-9.]+/g).slice(0,3).map(Number).map(linear); return .2126*c[0] + .7152*c[1] + .0722*c[2]; }
        return Array.from(document.querySelectorAll('.sw-home-kicker, .sw-home-lead, .sw-home-capabilities p, .sw-home-capabilities a, .sw-home-code-label, .sw-home-code-note, .sw-home-next p, .sw-home-next a, .sw-home-identity p, .sw-path-copy strong, .sw-path-copy > span, .sw-button')).every(e => {
            const style = getComputedStyle(e);
            const fg = luminance(style.color);
            let parent = e; while (parent && getComputedStyle(parent).backgroundColor === 'rgba(0, 0, 0, 0)') parent = parent.parentElement;
            const bg = parent ? luminance(getComputedStyle(parent).backgroundColor) : 1;
            return (Math.max(fg,bg)+.05)/(Math.min(fg,bg)+.05) >= 4.5;
        });
    }"""), f'Homepage contrast failed: {locale}'
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Homepage overflow: {locale}'
    width = page.viewport_size['width']
    page.screenshot(path=str(output / f'{locale}-homepage-{width}.png'))
    page.screenshot(path=str(output / f'{locale}-homepage-full-{width}.png'), full_page=True)
    # Core buttons must navigate and retain normal Back behavior.
    for target in ('installation', 'quickstart', 'usage'):
        page.locator(f'.sw-home-actions a[href="{target}.html"]').click()
        page.wait_for_url(base + locale + '/' + target + '.html')
        assert urlsplit(page.url).path == f'/{locale}/{target}.html'
        page.go_back()
        # Back can resolve before a same-document history transition settles.
        page.wait_for_url(base + locale + '/index.html')
        assert urlsplit(page.url).path == f'/{locale}/index.html'
    other = 'zh' if locale == 'en' else 'en'
    page.goto(base + locale + '/index.html?from=home#home-workflow')
    open_mobile_menu(page)
    page.locator(f'[data-sw-language="{other}"]').click()
    assert urlsplit(page.url).path == f'/{other}/index.html'
    assert urlsplit(page.url).fragment == 'sw-section-2'
    assert urlsplit(page.url).query == 'from=home'


def check_tutorials(page, base, locale, output):
    counts = {'installation': 2, 'modeling/gradient': 4, 'inversion/fwi': 6}
    for chapter, count in counts.items():
        page.goto(base + locale + '/' + chapter + '.html', wait_until='networkidle')
        figures = page.locator('figure.sw-science-figure')
        assert figures.count() == count, (locale, chapter)
        for figure in figures.all():
            img = figure.locator('img')
            assert img.get_attribute('alt'), (locale, chapter)
            assert img.evaluate('e => e.complete && e.naturalWidth > 500'), (locale, chapter)
            assert figure.locator('figcaption').inner_text().strip(), (locale, chapter)
            assert figure.bounding_box()['width'] <= page.locator('[role="main"]').bounding_box()['width'], (locale, chapter)
        assert page.locator('a[download][href$=".ipynb"]').count() == 1, (locale, chapter)
        download_url = page.locator('a[download][href$=".ipynb"]').get_attribute('href')
        response = page.request.get(__import__('urllib.parse', fromlist=['urljoin']).urljoin(page.url, download_url))
        assert response.ok, (locale, chapter)
        notebook = response.json()
        assert all(not c.get('outputs') and c.get('execution_count') is None for c in notebook['cells'] if c['cell_type'] == 'code')
        assert '0.1.0.dev9' in page.locator('[role="main"]').inner_text()
        if chapter == 'inversion/fwi':
            text = page.locator('[role="main"]').inner_text()
            assert '91.51%' in text and '0.86%' in text and '30.639' in text
            assert page.locator('#fwi-metrics').count() == 1
            page.locator('#fwi-metrics').evaluate("e => e.scrollIntoView({block:'start'})")
            page.screenshot(path=str(output / f'{locale}-fwi-metrics-{page.viewport_size["width"]}.png'))
        if chapter == 'installation':
            page.evaluate('window.scrollTo(0, 0)')
            open_mobile_menu(page)
            page.screenshot(path=str(output / f'{locale}-search-icon-{page.viewport_size["width"]}.png'))
            close_mobile_menu(page)
    # Old localized and positional bookmarks keep their original meaning.
    old = {'id1': 'fwi-wiring', 'id2': 'fwi-loop', 'id3': 'fwi-limits'} if locale == 'zh' else {
        'run-one-update': 'fwi-wiring', 'key-points-for-the-loop': 'fwi-loop', 'validation-limits': 'fwi-limits'}
    page.goto(base + locale + '/inversion/fwi.html')
    for alias, target in old.items():
        assert page.locator(f'[id="{alias}"]').evaluate('e => e.closest("section").id') == target
    for alias, target in {'sw-section-1': 'fwi-wiring', 'sw-section-2': 'fwi-loop', 'sw-section-3': 'fwi-limits'}.items():
        assert page.locator(f'[id="{alias}"]').evaluate('e => e.closest("section").id') == target


def check_forward_modeling(page, base, locale, output):
    width = page.viewport_size['width']
    page.goto(base + locale + '/modeling/wave-propagation.html', wait_until='networkidle')
    targets = ['wave-propagation', 'wave-vrz', 'wave-vrz-details', 'wave-vrz-limits',
               'wave-vti', 'wave-vti-details', 'wave-vti-limits']
    assert page.locator('[role="main"] section[data-sw-anchor]').evaluate_all('items => items.map(e => e.dataset.swAnchor)') == targets
    toc = page.locator('.sw-page-toc')
    assert toc.locator('a').evaluate_all('items => items.map(e => e.getAttribute("href"))') == ['#' + target for target in targets[1:]]
    assert 'starwave.vrz' in page.locator('#wave-vrz').inner_text()
    assert 'starwave.vti' in page.locator('#wave-vti').inner_text()
    page.screenshot(path=str(output / f'{locale}-wave-propagation-{width}.png'))
    for target in targets[1:]:
        page.goto(base + locale + '/modeling/wave-propagation.html?from=modeling#' + target)
        other = 'en' if locale == 'zh' else 'zh'
        open_mobile_menu(page)
        page.locator(f'[data-sw-language="{other}"]').click()
        assert urlsplit(page.url).path == f'/{other}/modeling/wave-propagation.html'
        assert urlsplit(page.url).fragment == target and urlsplit(page.url).query == 'from=modeling'
    page.goto(base + locale + '/modeling/acquisition.html', wait_until='networkidle')
    figure = page.locator('figure img')
    assert figure.count() == 1 and figure.get_attribute('alt')
    assert figure.evaluate('e => e.complete && e.naturalWidth > 0')
    assert figure.bounding_box()['width'] <= page.locator('[role="main"]').bounding_box()['width']
    assert page.locator('.highlight-python').count() == 2
    figure.evaluate("e => e.scrollIntoView({block:'center'})")
    page.screenshot(path=str(output / f'{locale}-acquisition-{width}.png'))
    page.goto(base + locale + '/docker.html', wait_until='networkidle')
    main = page.locator('[role="main"]')
    assert main.locator('svg[role="img"] title').count() == 1
    assert ('尚未发布' if locale == 'zh' else 'Unreleased') in main.inner_text()
    assert main.locator('pre').count() == 0
    assert main.locator('a[href="installation.html"]').count() >= 1
    page.screenshot(path=str(output / f'{locale}-docker-{width}.png'))


def check_reconstruction(page, base, locale, output, suffix=''):
    """Exercise the manual chapter and readable, locally scrollable diagrams."""
    page.goto(base + locale + '/modeling/reconstruction.html', wait_until='networkidle')
    page.evaluate('document.fonts.ready')
    main = page.locator('[role="main"]')
    title = '波场反传重建' if locale == 'zh' else 'Wavefield Reconstruction'
    assert main.locator('h1').count() == 1
    assert main.locator('h1').evaluate('e => e.firstChild.textContent.trim()') == title
    sections = main.locator('section[data-sw-anchor]')
    assert sections.evaluate_all('items => items.map(e => e.dataset.swAnchor)') == list(RECONSTRUCTION_SECTIONS)
    assert sections.evaluate_all('items => items.every(e => e.id === e.dataset.swAnchor)')
    assert len(main.inner_text()) >= (1400 if locale == 'zh' else 3500)
    toc = main.locator('.sw-page-toc')
    assert toc.count() == 1 and toc.is_visible()
    assert toc.locator('a').evaluate_all('items => items.map(e => e.getAttribute("href"))') == [
        '#' + target for target in RECONSTRUCTION_SECTIONS[1:]]
    for target in RECONSTRUCTION_SECTIONS[1:]:
        toc.locator(f'a[href="#{target}"]').click()
        assert urlsplit(page.url).fragment == target
        assert main.locator(f'section[id="{target}"]').count() == 1
    width = page.viewport_size['width']
    page.evaluate('window.scrollTo(0, 0)')
    page.screenshot(path=str(output / f'{locale}-reconstruction-top-{width}{suffix}.png'))
    figures = main.locator('figure.sw-reconstruction-figure')
    assert figures.count() == len(RECONSTRUCTION_FIGURES)
    for name, figure in zip(RECONSTRUCTION_FIGURES, figures.all()):
        img = figure.locator('img')
        assert img.count() == 1
        # Native lazy loading may leave later diagrams unfetched even after
        # networkidle. Trigger visibility, then wait for this exact image; the
        # same path also runs in the JavaScript-disabled browser context.
        figure.evaluate("e => e.scrollIntoView({block:'start'})")
        wait_for_native_condition(img,
            'img => img.complete && img.naturalWidth > 0 && img.naturalHeight > 0',
            f'Reconstruction image load: {locale}/{name}/{width}{suffix}')
        expected = f'/{locale}/_static/reconstruction/{name}-{locale}.svg'
        source = img.evaluate('e => e.currentSrc || e.src')
        assert urlsplit(source).path == expected and urlsplit(source).netloc == urlsplit(base).netloc
        assert img.evaluate('e => e.complete && e.naturalWidth > 0 && e.naturalHeight > 0')
        alt = img.get_attribute('alt') or ''
        assert len(alt) >= (20 if locale == 'zh' else 40)
        assert bool(re.search(r'[\u4e00-\u9fff]', alt)) == (locale == 'zh')
        caption = figure.locator('figcaption')
        assert caption.count() == 1 and caption.is_visible()
        assert len(caption.inner_text().strip()) >= (40 if locale == 'zh' else 100)
        assert caption.evaluate('e => parseFloat(getComputedStyle(e).fontSize) >= 14')
        assert bool(re.search(r'[\u4e00-\u9fff]', caption.inner_text())) == (locale == 'zh')
        response = page.request.get(source)
        assert response.ok and 'image/svg+xml' in response.headers.get('content-type', '')
        original = PROJECT / 'docs' / '_static' / 'reconstruction' / f'{name}-{locale}.svg'
        assert response.body() == original.read_bytes(), (locale, name)
        # Measure label size in the original SVG coordinate system, accounting
        # for transforms and the displayed image scale. Outlined glyphs retain
        # accessible label/font metadata so font-independent diagrams are also
        # tested rather than becoming an uninspectable bitmap.
        metrics = img.evaluate("""async img => {
            const text = await (await fetch(img.currentSrc || img.src)).text();
            const svg = new DOMParser().parseFromString(text, 'image/svg+xml').documentElement;
            const holder = document.createElement('div');
            holder.style.cssText = 'position:absolute;left:-100000px;top:0;visibility:hidden;';
            document.body.append(holder);
            try {
                holder.append(document.importNode(svg, true));
                const mounted = holder.querySelector('svg');
                const box = mounted.viewBox.baseVal;
                mounted.style.cssText = `width:${box.width}px;height:${box.height}px;max-width:none;`;
                holder.style.width = `${box.width}px`;
                const ratio = img.getBoundingClientRect().width / box.width;
                const canvas = mounted.getBoundingClientRect();
                const labels = Array.from(mounted.querySelectorAll('text, tspan, g[aria-label][data-font-size]'))
                    .filter(e => e.matches('g') || Array.from(e.childNodes).some(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim()));
                return labels.map(e => {
                    const matrix = e.getScreenCTM();
                    const scale = Math.min(Math.hypot(matrix.a, matrix.b), Math.hypot(matrix.c, matrix.d));
                    const nominal = parseFloat(e.dataset.fontSize || getComputedStyle(e).fontSize);
                    const bounds = e.getBBox();
                    const rendered = e.getBoundingClientRect();
                    return {label:e.getAttribute('aria-label') || e.textContent,
                            size:nominal * scale * ratio,
                            outlined:!e.matches('g') || Boolean(e.querySelector('path[d]')),
                            geometry:bounds.width > 0 && bounds.height > 0,
                            contained:rendered.left >= canvas.left - 1 && rendered.right <= canvas.right + 1 &&
                                      rendered.top >= canvas.top - 1 && rendered.bottom <= canvas.bottom + 1};
                });
            } finally { holder.remove(); }
        }""")
        assert len(metrics) >= 4 and all(label['size'] >= 12 and label['outlined'] and label['geometry'] and label['contained'] for label in metrics), (locale, name, width, metrics)
        assert figure.evaluate('e => e.getBoundingClientRect().width <= e.closest("[role=main]").getBoundingClientRect().width + 1')
        scroll = figure.locator('.sw-reconstruction-scroll')
        assert scroll.count() == 1
        assert scroll.get_attribute('role') == 'region' and scroll.get_attribute('tabindex') == '0'
        label = scroll.get_attribute('aria-label') or ''
        assert label and bool(re.search(r'[\u4e00-\u9fff]', label)) == (locale == 'zh')
        assert scroll.evaluate("e => ['auto', 'scroll'].includes(getComputedStyle(e).overflowX)")
        assert scroll.evaluate('e => e.getBoundingClientRect().left >= 0 && e.getBoundingClientRect().right <= innerWidth + 1')
        assert caption.evaluate('e => e.getBoundingClientRect().left >= 0 && e.getBoundingClientRect().right <= innerWidth + 1 && e.scrollWidth <= e.clientWidth + 1')
        if scroll.evaluate('e => e.scrollWidth > e.clientWidth + 1'):
            # Merely hiding overflow passes a page-width check but loses content.
            # Verify full horizontal reach and keyboard operation instead.
            dimensions = scroll.evaluate('e => ({width:e.clientWidth, total:e.scrollWidth})')
            scroll.evaluate('e => e.scrollLeft = e.scrollWidth')
            assert scroll.evaluate('e => e.scrollLeft') >= dimensions['total'] - dimensions['width'] - 1
            figure.evaluate("e => e.scrollIntoView({block:'start'})")
            page.screenshot(path=str(output / f'{locale}-reconstruction-{name}-scroll-end-{width}{suffix}.png'))
            scroll.evaluate('e => e.scrollLeft = 0')
            scroll.focus()
            scroll.press('ArrowRight')
            wait_for_native_condition(scroll,
                "e => e === document.activeElement && e.classList.contains('sw-reconstruction-scroll') && e.scrollLeft > 0",
                f'Reconstruction keyboard scroll: {locale}/{name}/{width}{suffix}')
            scroll.evaluate('e => e.scrollLeft = 0')
        figure.evaluate("e => e.scrollIntoView({block:'start'})")
        page.screenshot(path=str(output / f'{locale}-reconstruction-{name}-{width}{suffix}.png'))
        # A full element capture keeps every caption reviewable without shrinking
        # the entire long chapter into a single unreadable image.
        figure.screenshot(path=str(output / f'{locale}-reconstruction-{name}-figure-{width}{suffix}.png'))
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (locale, width)
    # Real links in both directions remain useful with JavaScript disabled.
    api_links = main.locator('a[href="../usage.html#elastic"], a[href="../usage.html#elastic-memory"], a[href="../usage.html#starwave.elastic"]')
    assert api_links.count() >= 1
    api_links.first.click()
    assert urlsplit(page.url).path == f'/{locale}/usage.html'
    assert urlsplit(page.url).fragment in {'elastic', 'elastic-memory', 'starwave.elastic'}
    backlink = page.locator('#elastic-memory a[href="modeling/reconstruction.html"], #elastic-memory a[href^="modeling/reconstruction.html#"]')
    assert backlink.count() >= 1
    backlink.first.click()
    assert urlsplit(page.url).path == f'/{locale}/modeling/reconstruction.html'
    assert urlsplit(page.url).fragment in ('', *RECONSTRUCTION_SECTIONS)


def check_reconstruction_language_switches(page, base):
    for locale in ('zh', 'en'):
        other = 'en' if locale == 'zh' else 'zh'
        for target in RECONSTRUCTION_SECTIONS:
            source = base + locale + '/modeling/reconstruction.html?from=reconstruction#' + target
            page.goto(source)
            open_mobile_menu(page)
            page.locator(f'[data-sw-language="{other}"]').click()
            assert urlsplit(page.url).path == f'/{other}/modeling/reconstruction.html'
            assert urlsplit(page.url).fragment == target
            assert urlsplit(page.url).query == 'from=reconstruction'
            assert page.locator(f'section[id="{target}"][data-sw-anchor="{target}"]').count() == 1
            page.go_back()
            page.wait_for_url(source)
            assert urlsplit(page.url).fragment == target
            page.go_forward()
            page.wait_for_url(base + other + '/modeling/reconstruction.html?from=reconstruction#' + target)


def check_presentation(page, base, locale, output):
    """Check the same-origin viewer plus usable mobile and no-JS alternatives."""
    page.goto(base + locale + '/presentation.html', wait_until='networkidle')
    viewer = page.locator('object.sw-pdf-viewer')
    assert viewer.count() == 1 and viewer.get_attribute('type') == 'application/pdf'
    assert viewer.get_attribute('title') and viewer.get_attribute('aria-describedby') == 'pdf-viewer-help'
    expected_path = f'/{locale}/_static/presentations/starwave-presentation.pdf'
    source = viewer.evaluate('e => e.data')
    assert urlsplit(source).path == expected_path and urlsplit(source).netloc == urlsplit(base).netloc
    assert viewer.locator('a').count() == 2, 'Missing native object fallback links'
    opener = page.locator('[data-sw-pdf-open]')
    download = page.locator('[data-sw-pdf-download]')
    for link in (opener, download):
        assert link.is_visible() and urlsplit(link.evaluate('e => e.href')).path == expected_path
        assert link.bounding_box()['height'] >= 44
    assert opener.get_attribute('target') == '_blank' and 'noopener' in opener.get_attribute('rel').split()
    assert download.get_attribute('download') == 'StarWave-Presentation.pdf'
    response = page.request.get(base.rstrip('/') + expected_path)
    assert response.ok and 'application/pdf' in response.headers.get('content-type', '')
    manifest = json.loads((PROJECT / 'docs/_static/presentations/manifest.json').read_text())
    assert hashlib.sha256(response.body()).hexdigest() == manifest['sha256']
    assert not response.headers.get('content-disposition', '').lower().startswith('attachment')
    with page.expect_download() as event:
        download.click()
    item = event.value
    assert item.suggested_filename == 'StarWave-Presentation.pdf' and item.failure() is None
    assert hashlib.sha256(Path(item.path()).read_bytes()).hexdigest() == manifest['sha256']
    with page.expect_popup() as event:
        opener.click()
    popup = event.value
    popup.wait_for_url('**/starwave-presentation.pdf')
    assert urlsplit(popup.url).path == expected_path
    popup.close()
    width = page.viewport_size['width']
    if width <= 768:
        assert not viewer.is_visible() and page.locator('.sw-pdf-mobile').is_visible()
    else:
        assert viewer.is_visible() and not page.locator('.sw-pdf-mobile').is_visible()
        box = viewer.bounding_box()
        assert box['height'] >= 540 and box['width'] > 200
        assert box['x'] + box['width'] <= width
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.evaluate('window.scrollTo(0, 0)')
    page.screenshot(path=str(output / f'{locale}-presentation-{width}.png'), full_page=True)


def check_gsls_api(page, base, locale, output):
    page.goto(base + locale + '/usage.html#visco-gsls', wait_until='networkidle')
    main = page.locator('[role="main"] #visco-gsls')
    assert main.count() == 1
    assert main.evaluate("e => e.previousElementSibling.id") == 'elastic-vrr-api'
    assert main.evaluate("e => e.nextElementSibling.id") == 'gsls-vr'
    gsls_vr = page.locator('[role="main"] #gsls-vr')
    assert gsls_vr.count() == 1
    assert gsls_vr.evaluate("e => e.nextElementSibling.id") == 'gpr'
    for name in ('visco_gsls_vrr', 'visco_gsls_vrz', 'gsls_reflectivity',
                 'visco_gsls_coefficients.prepare_fixed_band_fit'):
        assert gsls_vr.locator('[id="starwave.' + name + '"]').count() == 1
    assert gsls_vr.locator('#gsls-fixed-q').count() == 1
    gpr = page.locator('[role="main"] #gpr')
    assert gpr.count() == 1
    assert gpr.evaluate("e => e.nextElementSibling.id") == 'native-runtime'
    assert main.locator('dl.py.function').count() == 3
    for name in ('visco_gsls', 'prepare_visco_gsls', 'visco_gsls_native_status'):
        assert main.locator('[id="starwave.' + name + '"]').count() == 1
    assert 'Pa/m²' in main.inner_text() and 'max_vel' in main.inner_text()
    for anchor in ('modes', 'memory', 'provider', 'coefficients', 'runtime'):
        assert main.locator(f'[id="visco-gsls-{anchor}"]').count() == 1
    for name in ('visco_sls', 'prepare_visco_sls', 'visco_sls_native_status'):
        assert main.locator('[id="starwave.' + name + '"]').count() == 0
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert main.locator(':scope > h2').inner_text().startswith('GSLS Function')
    assert abs(main.locator(':scope > h2').evaluate('e => parseFloat(getComputedStyle(e).fontSize)') - 30.6) < .01
    page.screenshot(path=str(output / f'{locale}-gsls-api-{page.viewport_size["width"]}.png'))
    page.goto(base + locale + '/usage.html?from=gsls-check#visco-gsls-gradients')
    other = 'en' if locale == 'zh' else 'zh'
    open_mobile_menu(page)
    page.locator(f'[data-sw-language="{other}"]').click()
    assert urlsplit(page.url).path == f'/{other}/usage.html'
    assert urlsplit(page.url).fragment == 'visco-gsls-gradients'
    assert urlsplit(page.url).query == 'from=gsls-check'


def check_search(page, base):
    for locale in ('en', 'zh'):
        page.goto(base + locale + '/index.html')
        open_mobile_menu(page)
        search = page.locator('#rtd-search-form input[name="q"]')
        assert search.is_visible()
        search.fill('illumination')
        search.press('Enter')
        page.wait_for_url(f'**/{locale}/search.html?*')
        assert 'q=illumination' in urlsplit(page.url).query
        page.wait_for_function('document.querySelectorAll("#search-results li").length > 0')
        expected_status = '搜索完成' if locale == 'zh' else 'Search finished'
        page.wait_for_function("expected => document.querySelector('.search-summary')?.textContent.includes(expected)", arg=expected_status)
        links = page.locator('#search-results li a').evaluate_all('(items) => items.map(a => a.href)')
        assert links and all(f'/{locale}/' in urlsplit(link).path and '/api/' not in urlsplit(link).path for link in links), links
        enter_results = {urlsplit(link).path for link in links}
        page.goto(base + locale + '/index.html')
        open_mobile_menu(page)
        page.locator('#rtd-search-form input[name="q"]').fill('illumination')
        page.locator('.sw-search-submit').click()
        page.wait_for_url(f'**/{locale}/search.html?*')
        page.wait_for_function('document.querySelectorAll("#search-results li").length > 0')
        page.wait_for_function("expected => document.querySelector('.search-summary')?.textContent.includes(expected)", arg=expected_status)
        click_results = page.locator('#search-results li a').evaluate_all('(items) => items.map(a => a.href)')
        assert enter_results == {urlsplit(link).path for link in click_results}, (locale, click_results)
        index = page.evaluate('Search._index')
        assert 'usage' in index['docnames'] and not any(name.startswith('api/') for name in index['docnames']), index['docnames']
        assert {'modeling/wave-propagation', 'modeling/acquisition', 'modeling/reconstruction', 'docker', 'presentation'} <= set(index['docnames'])
        assert not {'modeling/vrz', 'modeling/vti', 'visco-gsls', 'vrr'} & set(index['docnames'])
        # Sphinx groups dotted functions under starwave.common rather than
        # starwave. Preserve all original search assertions and cover both.
        objects = {
            '.'.join(filter(None, (prefix.removeprefix('starwave').lstrip('.'), item[4]))): item[0]
            for prefix, items in index['objects'].items()
            if prefix == 'starwave' or prefix.startswith('starwave.')
            for item in items
        }
        api_names = documented_api_names(page, base, locale)
        assert set(api_names) <= objects.keys(), objects
        assert all(index['docnames'][objects[name]] == 'usage' for name in api_names), objects
        for name in ('visco_gsls', 'prepare_visco_gsls', 'visco_gsls_native_status'):
            assert name in objects and index['docnames'][objects[name]] == 'usage', objects
        other = 'zh' if locale == 'en' else 'en'
        open_mobile_menu(page)
        page.locator(f'[data-sw-language="{other}"]').click()
        assert urlsplit(page.url).path == f'/{other}/search.html'
        assert 'q=illumination' in urlsplit(page.url).query
        if locale == 'zh':
            page.goto(base + 'zh/search.html?q=' + quote('梯度'))
            page.wait_for_function('document.querySelectorAll("#search-results li").length > 0')
            # Sphinx appends ranked results asynchronously; the first result
            # is not evidence that the complete result set has finished.
            page.wait_for_function("document.querySelector('.search-summary')?.textContent.includes('搜索完成')")
            cjk_links = page.locator('#search-results li a').evaluate_all('(items) => items.map(a => a.href)')
            assert any(urlsplit(link).path == '/zh/modeling/gradient.html' for link in cjk_links), cjk_links
            assert all('/zh/' in urlsplit(link).path for link in cjk_links), cjk_links
        page.goto(base + locale + '/search.html?q=zzzznosuchstarwaveresult')
        expected_status = '搜索未找到匹配页面' if locale == 'zh' else 'Your search did not match any documents'
        page.wait_for_function("expected => document.querySelector('.search-summary')?.textContent.includes(expected)", arg=expected_status)




def check_wavefield_examples(page, base, output):
    """Six equation rows, real formulas, byte-preserved downloads and mobile scrolling."""
    for width in (1440, 390, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        for locale in ('zh', 'en'):
            page.goto(base + locale + '/examples/wavefield-snapshots.html', wait_until='networkidle')
            check_navigation(page, locale, 'examples/wavefield-snapshots.html')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.wait_for_function("document.querySelectorAll('mjx-container').length >= 8", timeout=60000)
            assert page.locator('mjx-merror').count() == 0
            assert page.locator('figure.sw-wavefield-family').count() == 6
            page.screenshot(path=str(output / f'{locale}-wavefield-top-{width}.png'))
            for family in ('acoustic', 'elastic', 'vti', 'vrz', 'vrr', 'gsls'):
                figure = page.locator(f'figure[data-family="{family}"]')
                figure.scroll_into_view_if_needed()
                assert figure.locator('img').count() == 3
                for img in figure.locator('img').all():
                    wait_for_native_condition(img, 'e => e.complete && e.naturalWidth > 0', 'Wavefield2D panel')
                viewport = figure.locator('.sw-example-viewport')
                assert viewport.get_attribute('tabindex') == '0'
                assert viewport.evaluate('e => e.getBoundingClientRect().right <= innerWidth + 1')
                if width <= 390:
                    assert viewport.evaluate('e => e.scrollWidth > e.clientWidth')
                    viewport.focus()
                    viewport.evaluate('e => e.scrollLeft = e.scrollWidth')
                    assert viewport.evaluate('e => e.scrollLeft >= e.scrollWidth - e.clientWidth - 1')
                    viewport.evaluate('e => e.scrollLeft = 0')
                figure.screenshot(path=str(output / f'{locale}-wavefield-{family}-{width}.png'))
                response = page.request.get(base + locale + '/_static/wavefield2d/data/' + family + '_snapshots.npz')
                assert response.status == 200
                expected = (PROJECT / 'docs/_static/wavefield2d/data' / (family + '_snapshots.npz')).read_bytes()
                assert hashlib.sha256(response.body()).digest() == hashlib.sha256(expected).digest()
            for name in ('model_context', 'vti_isotropic_control', 'gsls_lossless_comparison'):
                img = page.locator(f'img[src$="/{name}.png"]')
                img.scroll_into_view_if_needed()
                wait_for_native_condition(img, 'e => e.complete && e.naturalWidth > 0', 'Wavefield2D control')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            other = 'en' if locale == 'zh' else 'zh'
            open_mobile_menu(page)
            page.locator(f'[data-sw-language="{other}"]').click()
            assert urlsplit(page.url).path == f'/{other}/examples/wavefield-snapshots.html'


def check_scalar3d_examples(page, base, output):
    """Verify native typography, all figures, mobile scrolling and the complete ZIP."""
    asset_root = PROJECT / 'docs' / '_static' / 'scalar3d'
    package = json.loads((asset_root / 'downloads/package/package.json').read_text())
    for width in (1440, 390, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        for locale in ('zh', 'en'):
            for case in ('index', 'enclosed', 'surface', 'layered', 'reproduce'):
                page.goto(base + locale + '/examples/' + case + '.html', wait_until='networkidle')
                captions = page.locator('.wy-menu-vertical .caption-text').all_text_contents()
                assert captions.count('Example') == 1 and captions.index('Usage') < captions.index('Example')
                title = page.locator('.sw-example-page > h1')
                style = title.evaluate("e => ({size:parseFloat(getComputedStyle(e).fontSize),font:getComputedStyle(e).fontFamily,weight:getComputedStyle(e).fontWeight})")
                assert abs(style['size'] - 40.8) < .01 and 'Georgia' in style['font'] and style['weight'] == '400'
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (locale,case,width)
                if case in ('enclosed','surface','layered'):
                    figures = page.locator('figure.sw-example-figure')
                    assert figures.count() == 7
                    for index, figure in enumerate(figures.all()):
                        figure.scroll_into_view_if_needed()
                        image = figure.locator('img')
                        wait_for_native_condition(image, 'e => e.complete && e.naturalWidth > 0', 'Scalar3D image load')
                        assert image.get_attribute('alt') and len(figure.locator('figcaption').inner_text()) > 35
                        viewport = figure.locator('.sw-example-viewport')
                        assert viewport.get_attribute('tabindex') == '0'
                        assert viewport.evaluate('e => e.getBoundingClientRect().right <= innerWidth + 1')
                        if width <= 390:
                            assert viewport.evaluate('e => e.scrollWidth > e.clientWidth')
                            viewport.focus();page.keyboard.press('End')
                            viewport.evaluate('e => e.scrollLeft = e.scrollWidth')
                            assert viewport.evaluate('e => e.scrollLeft > 0')
                        if index in (0,4):
                            figure.screenshot(path=str(output / f'{locale}-example-{case}-{index}-{width}.png'))
                if case == 'reproduce':
                    assert page.locator('[data-sw-package-download]').is_visible()
                    assert not page.locator('#package-cancel').is_visible()
                    page.screenshot(path=str(output / f'{locale}-example-downloads-{width}.png'), full_page=True)
    # Desktop interruption: fail part02 three times, then resume the same button.
    page.set_viewport_size({'width':1440,'height':1000})
    page.goto(base+'en/examples/reproduce.html')
    failed_url='**/'+package['parts'][1]['file']
    page.route(failed_url, lambda route: route.abort())
    page.locator('[data-sw-package-download]').click()
    page.wait_for_function("document.getElementById('package-status').textContent.includes('Download incomplete')", timeout=60000)
    assert page.locator('[data-sw-package-download]').is_enabled()
    page.unroute(failed_url)
    with page.expect_download(timeout=180000) as event:
        page.locator('[data-sw-package-download]').click()
    download=event.value
    assert download.suggested_filename==package['filename'] and download.failure() is None
    assert hashlib.sha256(Path(download.path()).read_bytes()).hexdigest()==package['sha256']
    page.wait_for_function("document.getElementById('package-status').textContent.includes('Complete ZIP verified')")
    # A fresh narrow-phone run also assembles one standard ZIP with the exact bytes.
    page.set_viewport_size({'width':390,'height':844})
    page.goto(base+'zh/examples/reproduce.html')
    with page.expect_download(timeout=180000) as event:
        page.locator('[data-sw-package-download]').click()
    download=event.value
    assert download.failure() is None and hashlib.sha256(Path(download.path()).read_bytes()).hexdigest()==package['sha256']
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    # No-JavaScript fallback retains ordinary PDF/notebook links and a stdlib script.
    context=page.context.browser.new_context(java_script_enabled=False,viewport={'width':390,'height':844})
    plain=context.new_page();plain.goto(base+'en/examples/reproduce.html')
    assert plain.locator('a[href$="join_package.py"]').is_visible()
    assert plain.locator('a[href$="Scalar3D_enclosed_Results.ipynb"]').is_visible()
    assert plain.locator('a[download="Scalar3D-CUDA-Report.pdf"]').is_visible()
    context.close()

def check_sls_retirement(page, base):
    """Retired examples/downloads must be unavailable, not an archived feature."""
    for locale in ('', 'zh/', 'en/'):
        for relative in ('examples/visco-sls.html', '_static/sls/manifest.json',
                         '_static/sls/downloads/package/package.json',
                         '_static/sls/downloads/SLS_Example_Report.pdf'):
            response = page.request.get(base + locale + relative)
            assert response.status == 404, (locale, relative, response.status)
    for locale in ('zh', 'en'):
        page.goto(base + locale + '/index.html', wait_until='networkidle')
        assert page.locator('a[href*="examples/visco-sls"], a[href*="_static/sls/"]').count() == 0
        page.goto(base + locale + '/usage.html#visco-gsls', wait_until='networkidle')
        assert page.locator('[id="starwave.visco_gsls"]').count() == 1
        assert page.locator('a[href*="examples/visco-sls"], a[href*="_static/sls/"]').count() == 0


def landing_media_diagnostics(page):
    return page.evaluate("""() => ({userAgent: navigator.userAgent,
      videos: Array.from(document.querySelectorAll('video')).map(v => ({
        id: v.id, src: v.currentSrc, readyState: v.readyState, networkState: v.networkState,
        duration: Number.isFinite(v.duration) ? v.duration : null,
        time: v.currentTime, paused: v.paused, width: v.videoWidth, height: v.videoHeight,
        error: v.error ? {code: v.error.code, message: v.error.message} : null,
        h264: v.canPlayType('video/mp4; codecs="avc1.64001f"'),
        aac: v.canPlayType('audio/mp4; codecs="mp4a.40.2"'),
        decodedFrames: v.getVideoPlaybackQuality ? v.getVideoPlaybackQuality().totalVideoFrames : null
      }))})""")


def check_landing_page(page, base, output):
    """Public root introduction must not replace or break the bilingual manuals."""
    page.goto(base, wait_until='networkidle')
    assert page.locator('#storyVideo').count() == 1
    assert page.locator('#filmVideo').count() == 1
    assert page.locator('video[autoplay]').count() == 0
    assert page.locator('a[href="zh/"]').count() > 0
    assert page.locator('a[href="en/"]').count() > 0
    try:
        page.wait_for_function("Array.from(document.querySelectorAll('video')).every(v => v.readyState >= 1) || Array.from(document.querySelectorAll('video')).some(v => v.error)")
    finally:
        diagnostics = landing_media_diagnostics(page)
        diagnostics['browserVersion'] = page.context.browser.version
        (output / 'landing-media-diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
        print('Landing media diagnostics: ' + json.dumps(diagnostics), flush=True)
    assert all(v['error'] is None and v['readyState'] >= 1 for v in diagnostics['videos']), diagnostics
    # Decode/play both actual MP4s, rather than treating a 200 response as media success.
    for selector in ('#storyVideo', '#filmVideo'):
        player = page.locator(selector)
        player.evaluate('async v => {v.muted = true; await v.play();}')
        page.wait_for_function("selector => {const v=document.querySelector(selector); return !v.paused && v.currentTime > 0.2 && v.getVideoPlaybackQuality().totalVideoFrames > 0;}", arg=selector)
        player.evaluate('v => {v.pause(); v.currentTime = 0;}')
    assert page.locator('#filmVideo').evaluate('v => v.duration') == 60
    assert page.locator('#storyVideo').evaluate('v => v.duration') == 64
    page.locator('[data-time="28"]').click()
    page.wait_for_function("document.getElementById('filmVideo').currentTime >= 28")
    page.locator('#filmVideo').evaluate('v => v.pause()')
    page.locator('.gif-toggle[data-image="waveGif"]').click()
    assert page.locator('#waveGif').get_attribute('src').endswith('.png')
    page.emulate_media(reduced_motion='reduce')
    # matchMedia change is dispatched asynchronously after media emulation.
    # Wait for the complete accessible paused state, not merely the preference.
    page.wait_for_function("""() => ['waveGif', 'inversionGif'].every(id => {
        const img = document.getElementById(id);
        const button = document.querySelector(`.gif-toggle[data-image="${id}"]`);
        return img.getAttribute('src').endsWith('.png') &&
            button.textContent === '播放 GIF' &&
            button.getAttribute('aria-pressed') === 'false' &&
            button.getAttribute('aria-label').startsWith('播放 GIF：');
    })""", timeout=5000)
    for image_id in ('waveGif', 'inversionGif'):
        assert page.locator('#' + image_id).get_attribute('src').endswith('.png')
        toggle = page.locator(f'.gif-toggle[data-image="{image_id}"]')
        assert toggle.text_content() == '播放 GIF'
        assert toggle.get_attribute('aria-pressed') == 'false'
    for width in (1440, 1180, 390, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), f'Landing overflow: {width}'
        page.screenshot(path=str(output / f'landing-{width}.png'), full_page=True)
    page.emulate_media(reduced_motion='no-preference')
    page.set_viewport_size({'width': 1440, 'height': 1000})
    page.goto(base + '?from=landing-legacy#home-workflow')
    page.wait_for_url('**/zh/index.html?from=landing-legacy#*')
    context = page.context.browser.new_context(java_script_enabled=False)
    plain = context.new_page()
    plain.goto(base)
    assert plain.locator('#waveGif').get_attribute('src').endswith('.png')
    assert plain.locator('#inversionGif').get_attribute('src').endswith('.png')
    assert plain.locator('video[controls]').count() == 2
    context.close()


def check_agent_intro(page, base, output):
    """Public binary links work without enabling the unreleased platforms."""
    downloads = json.loads((PROJECT / "agent/manifest.json").read_text())["downloads"]
    assert downloads['windows']['released'] and downloads['linux']['released']
    assert not downloads['ios']['released']
    # Platforms can ship independently. Each download must match its own release.
    releases = 'https://github.com/StarrMoonn/StarWave-docs/releases'
    for width in (1440, 390, 320):
        page.set_viewport_size({'width': width, 'height': 900})
        page.goto(base + 'zh/index.html', wait_until='networkidle')
        page.locator('.sw-toolbar-agent').click()
        page.wait_for_url(base + 'agent/index.html')
        assert page.locator('.wy-nav-side').count() == 0
        assert page.locator('h1').count() == 1
        assert page.locator('.phone').evaluate_all('phones => phones.every(phone => phone.querySelector(".phone-screen").getBoundingClientRect().bottom <= phone.querySelector(".phone-nav").getBoundingClientRect().top + 1)')
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        assert page.locator('a[href^="https://github.com/"]').count() > 0
        assert page.locator('#start a.download-button').count() == 2
        assert page.locator('a[href*="StarrMoonn/StarWave-agent"]').count() == 0
        assert '设计预览' not in page.locator('body').inner_text()
        assert page.locator('.hero-note').inner_text() == 'Windows · Linux · iOS'
        assert page.locator('.hero .secondary').inner_text().startswith('探索界面')
        assert page.locator('.hero .secondary').get_attribute('href') == '#workspace'
        assert page.locator('.hero .eyebrow span, .workspace-heading .demo-pill, .stage-caption span:nth-child(2)').count() == 0
        assert page.locator('#start .download-details').count() == 2
        assert page.locator('#start .install-info:visible').count() == 0
        assert page.locator('#start .package-meta:visible').count() == 1
        page.locator('.hero a[href="#start"]').click()
        assert urlsplit(page.url).fragment == 'start'
        page.screenshot(path=str(output / f'agent-intro-{width}.png'), full_page=True)
        page.locator('footer a[href="../zh/index.html"]').click()
        page.wait_for_url(base + 'zh/index.html')
        page.goto(base + 'zh/index.html')
    page.goto(base + 'agent/index.html', wait_until='networkidle')
    assert page.locator('.phone').count() == 4
    assert page.locator('body').evaluate('(e) => getComputedStyle(e).backgroundColor') == 'rgb(255, 255, 255)'
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.reload(wait_until='networkidle')
    assert page.locator('.announcement').is_visible()
    assert page.locator('.nav nav').bounding_box()['x'] < 400
    assert page.locator('.qr-panel').is_visible()
    assert page.locator('.qr-image').get_attribute('src') == 'assets/page-qr.svg'
    assert page.locator('.qr-panel > a').get_attribute('href') == 'https://starrmoonn.github.io/StarWave-docs/agent/'
    page.locator('.qr-close').click()
    assert page.locator('.qr-panel').is_hidden()
    assert page.locator('.qr-toggle').evaluate('(e) => e === document.activeElement')
    page.keyboard.press('Enter')
    assert page.locator('.qr-panel').is_visible()
    page.keyboard.press('Escape')
    assert page.locator('.qr-panel').is_hidden()
    page.locator('.qr-toggle').click()
    page.locator('h1').click()
    assert page.locator('.qr-panel').is_hidden()
    page.locator('.nav a[href="#mobile"]').click()
    page.locator("#mobile .section-heading:not(.reveal-pending)").wait_for(state="visible")
    assert page.locator('.nav a[href="#mobile"]').get_attribute('aria-current') == 'location'
    page.set_viewport_size({'width': 390, 'height': 900})
    assert page.locator('.qr-widget').is_hidden()
    page.emulate_media(reduced_motion='reduce')
    page.reload(wait_until='networkidle')
    assert page.locator('.reveal-pending').count() == 0
    assert page.locator('.hero-stage .desktop').evaluate('(e) => getComputedStyle(e).transform') == 'none'
    page.emulate_media(reduced_motion='no-preference')
    tabs = page.locator('.platform-picker').get_by_role('tab')
    assert tabs.count() == 3
    for platform in ('windows', 'linux', 'ios'):
        tab = page.locator(f'#tab-{platform}')
        tab.click()
        assert tab.get_attribute('aria-selected') == 'true'
        assert page.locator(f'#panel-{platform}').is_visible()
        assert page.locator('.platform-panel:visible').count() == 1
        download = downloads[platform]
        if download['released']:
            panel = page.locator(f'#panel-{platform}')
            link = panel.locator('a.download-button')
            assert link.is_visible() and link.get_attribute('href') == download['url']
            assert link.get_attribute('aria-disabled') is None
            tag = download['release_url'].rsplit('/', 1)[-1]
            version = download['version']
            assert re.fullmatch(rf'agent-desktop-v{re.escape(version)}(?:-[\w.-]+)?', tag)
            assert download['release_url'] == f'{releases}/tag/{tag}'
            suffix = 'zip' if platform == 'windows' else 'tar.gz'
            assert download['url'] == f'{releases}/download/{tag}/StarWave-Desktop-{version}-{platform}-x64.{suffix}'
            assert download['checksum_url'] == download['url'] + '.sha256'
            assert panel.locator('a[href*="/releases/tag/"]').get_attribute('href') == download['release_url']
            meta = panel.locator('.package-meta').inner_text()
            assert download['version'] in meta and 'x64' in meta
            assert f"{download['size_bytes'] / 1000000:.1f} MB" in meta
            assert platform.title() in panel.locator('h3').inner_text()
            assert f'{platform.title()} x64' in link.get_attribute('aria-label')
            instructions = panel.locator('.install-info')
            summary = panel.locator('summary')
            assert instructions.is_hidden()
            summary.focus()
            page.keyboard.press('Enter')
            assert instructions.is_visible()
            text = instructions.inner_text()
            assert '已有 StarWave Hub' in text and '--demo' in text and '未签名' in text
            if platform == 'windows':
                assert 'SmartScreen' in text and 'StarWave-Rust.exe' in text
            else:
                assert f"glibc {download['minimum_glibc']}" in text and './StarWave-Rust' in text
            assert panel.locator('a[href$=".sha256"]').get_attribute('href') == download['checksum_url']
            assert instructions.locator('.digest').inner_text() == download['sha256']
            summary.click()
            assert instructions.is_hidden()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        else:
            assert page.locator(f'#panel-{platform} button').is_disabled()
            assert page.locator(f'#panel-{platform} a.download-button').count() == 0
    page.locator('#tab-ios').focus()
    page.keyboard.press('ArrowRight')
    assert page.locator('#tab-windows').get_attribute('aria-selected') == 'true'
    page.keyboard.press('End')
    assert page.locator('#tab-ios').get_attribute('aria-selected') == 'true'
    page.keyboard.press('Home')
    assert page.locator('#tab-windows').get_attribute('aria-selected') == 'true'
    page.keyboard.press('ArrowLeft')
    assert page.locator('#tab-ios').get_attribute('aria-selected') == 'true'
    page.goto(base + 'agent/index.html#panel-linux', wait_until='networkidle')
    assert page.locator('#panel-linux').is_visible()
    assert page.locator('#tab-linux').get_attribute('aria-selected') == 'true'
    resources = page.evaluate('performance.getEntriesByType("resource").map(e => e.name)')
    assert all(url.startswith(base) for url in resources), resources
    assert page.locator('form, iframe').count() == 0
    assert page.locator('a[download]').count() == 0
    plain_context = page.context.browser.new_context(java_script_enabled=False, viewport={'width': 390, 'height': 844})
    plain = plain_context.new_page()
    plain.goto(base + 'agent/index.html')
    assert plain.locator('h1').is_visible()
    assert plain.locator('.reveal-pending').count() == 0
    assert plain.locator('.qr-widget').is_hidden()
    assert plain.locator('.platform-panel:visible').count() == 3
    assert plain.locator('#panel-ios .download-button').is_disabled()
    for platform in ('windows', 'linux'):
        link = plain.locator(f'#panel-{platform} a.download-button')
        assert link.is_visible() and link.get_attribute('href') == downloads[platform]['url']
        panel = plain.locator(f'#panel-{platform}')
        panel.locator('summary').click()
        assert panel.locator('.digest').is_visible()
        assert panel.locator('.digest').inner_text() == downloads[platform]['sha256']
    assert plain.evaluate('document.documentElement.scrollWidth <= innerWidth')
    plain.locator('#tab-linux').click()
    assert urlsplit(plain.url).fragment == 'panel-linux'
    plain.locator('.hero a[href="#start"]').click()
    assert urlsplit(plain.url).fragment == 'start'
    plain.screenshot(path=str(output / 'agent-intro-390-nojs.png'), full_page=True)
    plain_context.close()


def check_workspace(page, base, locale, output):
    """Navigation enhancements stay additive and follow the rendered API set."""
    page.goto(base + locale + '/usage.html', wait_until='networkidle')
    entries = page.locator('#usage dt.sig[id]').count()
    assert entries > 0
    results = page.locator('#sw-api-results a')
    assert results.count() == entries
    query = page.locator('#sw-api-query')
    query.fill('vti')
    assert results.count() > 0
    assert all('vti' in name.lower() for name in results.all_text_contents())
    assert page.locator('#usage dt.sig[id]').count() == entries
    query.fill('no-such-api-xyz')
    assert results.count() == 0 and page.locator('.sw-api-status').inner_text()
    query.fill('scalar')
    first = results.first
    target = unquote(first.get_attribute('href')[1:])
    destination = first.evaluate('link => link.href')
    first.focus()
    page.keyboard.press('Enter')
    # Chrome can dispatch the fragment navigation after the key event returns.
    page.wait_for_url(destination)
    assert unquote(urlsplit(page.url).fragment) == target
    assert page.locator(f'[id="{target}"]').is_visible()
    page.go_back()
    query.fill('')
    assert results.count() == entries
    # Canonical section links must all resolve, including future additions.
    for href in page.locator('.sw-outline nav a').evaluate_all('items => items.map(a => a.getAttribute("href"))'):
        assert page.locator(f'[id="{unquote(href[1:])}"]').count() == 1, href
    assert page.locator('.sw-outline').evaluate("e => e.parentElement.classList.contains('sw-doc-layout')")
    details = page.locator('.sw-outline details')
    if page.viewport_size['width'] <= 1200:
        assert details.get_attribute('open') is None
        details.locator('summary').click()
        assert details.get_attribute('open') is not None
        details.locator('summary').click()
        assert details.get_attribute('open') is None
    release = page.locator('#usage > .sw-release-note')
    assert not release.evaluate('e => e.open')
    release.locator('summary').click()
    assert release.evaluate('e => e.open')
    release.locator('summary').click()
    assert not release.evaluate('e => e.open')
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(output / f'{locale}-workspace-{page.viewport_size["width"]}.png'))


def check(root, browser_path=None, browser_channel="chromium"):
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_port}/'
    output = PROJECT / '_build' / 'qa'
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    try:
        with sync_playwright() as playwright:
            # Full Chromium's new headless mode includes the native PDF viewer;
            # Playwright's default headless shell does not mirror that UI.
            options = {'executable_path': browser_path} if browser_path else {'channel': browser_channel}
            browser = playwright.chromium.launch(**options)
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            page.on('pageerror', lambda error: errors.append(str(error)))
            check_agent_intro(page, base, output)
            check_landing_page(page, base, output)
            check_scalar3d_examples(page, base, output)
            check_wavefield_examples(page, base, output)
            check_sls_retirement(page, base)
            for size in ({'width': 1440, 'height': 1000}, {'width': 1180, 'height': 760}, {'width': 390, 'height': 844}):
                page.set_viewport_size(size)
                for locale in ('zh', 'en'):
                    for path in sorted((root / locale).rglob('*.html')):
                        if path.relative_to(root / locale).parts[0] in {'api', '_static'} or path.relative_to(root / locale).as_posix() in {'modeling/vrz.html', 'modeling/vti.html', 'visco-sls.html'}:
                            continue  # Compatibility pages are tested separately.
                        relative = path.relative_to(root).as_posix()
                        page.goto(base + relative, wait_until='networkidle')
                        check_navigation(page, locale, relative)
                        if not page.evaluate('document.documentElement.scrollWidth <= innerWidth'):
                            page.screenshot(path=str(output / f'overflow-{locale}-{path.stem}-{size["width"]}.png'), full_page=True)
                            wide = page.evaluate("""Array.from(document.querySelectorAll('body *')).filter(e => e.getBoundingClientRect().right > innerWidth).map(e => ({tag:e.tagName, classes:e.className, text:e.textContent.slice(0,120)})).slice(-12)""")
                            raise AssertionError(f'Horizontal overflow: {relative} at {size}; {wide}')
                    page.goto(base + locale + '/usage.html', wait_until='networkidle')
                    check_usage(page, locale, output)
                    check_workspace(page, base, locale, output)
                    check_tutorials(page, base, locale, output)
                    check_homepage(page, base, locale, output)
                    check_forward_modeling(page, base, locale, output)
                    check_reconstruction(page, base, locale, output)
                    check_presentation(page, base, locale, output)
                    check_gsls_api(page, base, locale, output)
                check_search(page, base)
            # Narrow phones and the smallest desktop sidebar layouts exercise
            # the homepage breakpoints without duplicating the entire API suite.
            for size in ({'width': 320, 'height': 740}, {'width': 820, 'height': 900}, {'width': 1024, 'height': 900}):
                page.set_viewport_size(size)
                for locale in ('zh', 'en'):
                    check_homepage(page, base, locale, output)
                    page.goto(base + locale + '/usage.html', wait_until='networkidle')
                    check_usage(page, locale, output)
                    if not page.evaluate('document.documentElement.scrollWidth <= innerWidth'):
                        wide_text = page.evaluate('''() => {
                            const walker = document.createTreeWalker(document.querySelector('.rst-content'), NodeFilter.SHOW_TEXT);
                            const result = [];
                            for (let node; (node = walker.nextNode());) {
                                const range = document.createRange(); range.selectNodeContents(node);
                                if ([...range.getClientRects()].some(r => r.right > innerWidth + .5))
                                    result.push({text:node.textContent.slice(0,160), tag:node.parentElement.tagName});
                            }
                            return result.slice(0,30);
                        }''')
                        raise AssertionError(f'Usage overflow: {locale} {size}; {wide_text}')
                    open_mobile_menu(page)
                    check_navigation(page, locale, 'usage.html')
                    close_mobile_menu(page)
                    check_forward_modeling(page, base, locale, output)
                    check_reconstruction(page, base, locale, output)
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (locale, size)
            page.set_viewport_size({'width': 390, 'height': 844})
            page.goto(base + 'zh/usage.html')
            open_mobile_menu(page)
            page.screenshot(path=str(output / 'zh-mobile-navigation.png'))
            close_mobile_menu(page)
            open_mobile_menu(page)
            close_mobile_menu(page)
            assert '开始使用' in page.locator('.wy-nav-side').inner_text()
            page.goto(base + 'zh/api/scalar.html?q=illumination#id4')
            page.wait_for_url('**/zh/usage.html?q=illumination#scalar-examples')
            open_mobile_menu(page)
            page.locator('[data-sw-language="en"]').click()
            assert urlsplit(page.url).path == '/en/usage.html'
            assert urlsplit(page.url).fragment == 'scalar-examples'
            assert urlsplit(page.url).query == 'q=illumination'
            open_mobile_menu(page)
            page.locator('[data-sw-language="zh"]').click()
            assert urlsplit(page.url).path == '/zh/usage.html'
            assert urlsplit(page.url).fragment == 'scalar-examples'
            page.go_back()
            page.wait_for_url(base + 'en/usage.html?q=illumination#scalar-examples')
            assert urlsplit(page.url).path == '/en/usage.html'
            page.go_forward()
            page.wait_for_url(base + 'zh/usage.html?q=illumination#scalar-examples')
            assert urlsplit(page.url).path == '/zh/usage.html'
            for name in documented_api_names(page, base, 'zh'):
                fullname = name if name == 'starwave.vrr' else f'starwave.{name}'
                page.goto(base + f'zh/usage.html#{fullname}')
                open_mobile_menu(page)
                page.locator('[data-sw-language="en"]').click()
                assert urlsplit(page.url).path == '/en/usage.html'
                assert urlsplit(page.url).fragment == fullname
                assert page.locator(f'[id="{fullname}"]').count() == 1
            check_born(page, base, output)
            check_vrr(page, base, output)
            check_heading_language_switches(page, base)
            check_reconstruction_language_switches(page, base)
            check_redirects(page, base)
            page.goto(base + 'en/index.html')
            page.keyboard.press('Tab')
            assert page.locator('.skip-link').evaluate('(e) => e === document.activeElement')
            page.keyboard.press('Enter')
            assert page.locator('#main-content').evaluate('(e) => e === document.activeElement')
            context = browser.new_context(java_script_enabled=False, viewport={'width': 1440, 'height': 1000})
            plain = context.new_page()
            plain.goto(base + 'en/usage.html')
            assert plain.locator('.sw-page-toc').is_visible()
            plain.locator('.sw-page-toc a[href="#scalar"]').click()
            assert urlsplit(plain.url).fragment == 'scalar'
            for href in plain.locator('.sw-page-toc a').evaluate_all('(items) => items.map(a => a.getAttribute("href"))'):
                target = unquote(href[1:])
                plain.locator(f'.sw-page-toc a[href="#{target}"]').click()
                assert urlsplit(plain.url).fragment == target
            plain.locator('[data-sw-language="zh"]').click()
            assert urlsplit(plain.url).path == '/zh/usage.html'
            for prefix in ('', 'zh/', 'en/'):
                for old in ('visco-gsls.html', 'visco-sls.html'):
                    plain.goto(base + prefix + old)
                    plain.locator('[data-sw-language="en"]').click()
                    assert urlsplit(plain.url).path == '/en/usage.html'
                    assert urlsplit(plain.url).fragment == 'visco-gsls'
                plain.goto(base + prefix + 'vrr.html')
                plain.locator('[data-sw-language="en"]').click()
                assert urlsplit(plain.url).path == '/en/usage.html'
                assert urlsplit(plain.url).fragment == 'vrr'
                for name in ('index', 'scalar', 'vrz', 'vti'):
                    plain.goto(base + f'{prefix}api/{name}.html')
                    plain.locator('[data-sw-language="en"]').click()
                    assert urlsplit(plain.url).path == '/en/usage.html'
                    assert urlsplit(plain.url).fragment == ('usage' if name == 'index' else name)
                for name in ('vrz', 'vti'):
                    plain.goto(base + f'{prefix}modeling/{name}.html')
                    plain.locator('[data-sw-language="en"]').click()
                    assert urlsplit(plain.url).path == '/en/modeling/wave-propagation.html'
                    assert urlsplit(plain.url).fragment == 'wave-' + name
            for locale in ('zh', 'en'):
                for size in ({'width': 1440, 'height': 1000}, {'width': 390, 'height': 844}):
                    plain.set_viewport_size(size)
                    check_presentation(plain, base, locale, output)
                    check_reconstruction(plain, base, locale, output, suffix='-nojs')
                plain.set_viewport_size({'width': 1440, 'height': 1000})
                plain.goto(base + locale + '/modeling/reconstruction.html')
                other = 'en' if locale == 'zh' else 'zh'
                plain.locator(f'[data-sw-language="{other}"]').click()
                assert urlsplit(plain.url).path == f'/{other}/modeling/reconstruction.html'
                plain.goto(base + locale + '/index.html')
                assert plain.locator('.sw-home-logo').is_visible()
                plain.locator('.sw-home-actions a[href="quickstart.html"]').click()
                assert urlsplit(plain.url).path == f'/{locale}/quickstart.html'
                plain.goto(base + locale + '/index.html')
                plain.locator('#rtd-search-form input[name="q"]').fill('gradient')
                plain.locator('.sw-search-submit').click()
                assert urlsplit(plain.url).path == f'/{locale}/search.html'
                assert dict(parse_qsl(urlsplit(plain.url).query))['q'] == 'gradient'
                # Form navigation works without JS; Sphinx result rendering still requires JS.
            context.close()
            browser.close()
        check_agent_gallery(base + 'agent/', browser_path, browser_channel)
        assert not errors, errors
        print('PASS: flat desktop/mobile navigation, Usage TOC and API fields, reconstruction figures and readable scrolling, search, direct legacy routes, language anchors, history, keyboard, PDF preview/download, and no-JS fallback.')
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT / '_build' / 'html')
    parser.add_argument('--browser-path')
    parser.add_argument('--browser-channel', choices=('chromium', 'chrome'), default='chromium')
    args = parser.parse_args()
    check(args.root.resolve(), args.browser_path, args.browser_channel)
