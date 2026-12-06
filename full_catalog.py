"""Complete original 25-category PC parts catalogue.

This complements, rather than replaces, the curated 11-category compatibility
engine. Rows without prices remain searchable but cannot be priced as add-ons.
Additional add-ons are never claimed to be physically/electrically compatible.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import pandas as pd

import pc_engine as E

RAW_TO_ENGINE = {
    'cpu': 'cpu', 'video-card': 'gpu', 'motherboard': 'mobo',
    'memory': 'ram', 'internal-hard-drive': 'ssd',
    'power-supply': 'psu', 'case': 'case', 'cpu-cooler': 'cooler',
    'monitor': 'monitor', 'keyboard': 'keyboard', 'mouse': 'mouse',
}
LABELS = {
    'case-accessory': 'Case accessories', 'case-fan': 'Case fans',
    'cpu-cooler': 'CPU coolers', 'external-hard-drive': 'External drives',
    'fan-controller': 'Fan controllers', 'headphones': 'Headphones / headsets',
    'internal-hard-drive': 'Internal SSDs / HDDs', 'memory': 'RAM / memory',
    'motherboard': 'Motherboards', 'optical-drive': 'Optical drives',
    'os': 'Operating systems', 'power-supply': 'Power supplies',
    'sound-card': 'Sound cards', 'thermal-paste': 'Thermal paste',
    'video-card': 'Graphics cards', 'wired-network-card': 'Wired network cards',
    'wireless-network-card': 'Wi-Fi network cards',
    'ups': 'UPS / battery backup', 'webcam': 'Webcams',
    'speakers': 'Speakers', 'monitor': 'Monitors', 'keyboard': 'Keyboards',
    'mouse': 'Mice', 'cpu': 'Processors', 'case': 'PC cases',
}
ADDON_CATEGORIES = tuple(sorted(set(LABELS) - set(RAW_TO_ENGINE)))
ADDON_ALIASES = {
    'headphones': ['headphones', 'headphone', 'headset', 'headsets', 'earphones', 'earbuds'],
    'speakers': ['speakers', 'speaker', 'sound bar', 'soundbar'],
    'webcam': ['webcam', 'web cam', 'web camera', 'camera for calls'],
    'external-hard-drive': ['external hard drive', 'external hdd', 'external ssd', 'portable hard drive'],
    'case-fan': ['case fan', 'case fans', 'rgb fan', 'rgb fans', 'pc fan', 'casing fan', 'chassis fan'],
    'fan-controller': ['fan controller', 'fan hub', 'rgb controller'],
    'wireless-network-card': ['wifi card', 'wi-fi card', 'wireless network card', 'wifi adapter', 'wi fi adapter'],
    'wired-network-card': ['ethernet card', 'lan card', 'wired network card', 'network interface card'],
    'sound-card': ['sound card', 'audio card'],
    'ups': ['ups backup', 'battery backup', 'uninterruptible power supply', 'ups power'],
    'os': ['operating system', 'windows license', 'windows licence', 'windows 11', 'windows 10', 'os license'],
    'thermal-paste': ['thermal paste', 'thermal compound', 'cpu paste'],
    'optical-drive': ['optical drive', 'dvd drive', 'blu ray drive', 'bluray drive', 'cd drive'],
    'case-accessory': ['case accessory', 'case accessories', 'pc case accessory'],
}


def detect_addon_mentions(text: str) -> list[str]:
    """Conservative opt-in suggestions; negated mentions are not auto-selected."""
    text = str(text or '').lower().replace('’', "'")
    selected = []
    for category, phrases in ADDON_ALIASES.items():
        for phrase in phrases:
            matches = list(re.finditer(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text))
            if not matches:
                continue
            positive = False
            for match in matches:
                # Negation is limited to the immediate local phrase; longer,
                # multi-item exclusions should still be reviewed by the user.
                prefix = text[max(0, match.start()-34):match.start()]
                if re.search(r"(?:\bno\b|\bwithout\b|\bavoid\b|\bnot\b|don't\s+need|dont\s+need|\btak\s*nak\b|\bxnak\b|\bexclude\b)\s+(?:(?:a|an|any|the|new)\s+)?$", prefix):
                    continue
                positive = True
            if positive:
                selected.append(category)
                break
    return selected


def read_catalogue(directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load all original CSV rows/columns; do not silently trim unpriced rows."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Original catalogue folder is missing: {directory}')
    result = {}
    for path in sorted(directory.glob('*.csv')):
        df = pd.read_csv(path, low_memory=False).copy()
        if 'name' not in df.columns or 'price' not in df.columns:
            continue
        # Dataframe index is stable within each source file for item selection.
        df.insert(0, '_row_id', range(len(df)))
        df['_price_numeric'] = pd.to_numeric(df['price'], errors='coerce')
        result[path.stem] = df
    if not result:
        raise ValueError(f'No valid product CSV files were found in {directory}')
    return result


def coverage(catalogue: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for category, frame in sorted(catalogue.items()):
        rows.append({
            'Category': LABELS.get(category, category.replace('-', ' ').title()),
            'CSV': category + '.csv',
            'Products': len(frame),
            'Priced products': int(frame['_price_numeric'].gt(0).sum()),
            'Original attributes': len([col for col in frame.columns if not col.startswith('_')]),
            'Used in compatibility engine': category in RAW_TO_ENGINE,
            'Optional add-on supported': category in ADDON_CATEGORIES,
        })
    return pd.DataFrame(rows)


def search(catalogue: Mapping[str, pd.DataFrame], category: str,
           query: str = '', max_price_myr: float | None = None,
           attribute: str = '', attribute_query: str = '',
           only_priced: bool = False) -> pd.DataFrame:
    """Search original values across *all* source columns, not a fixed subset."""
    if category not in catalogue:
        raise KeyError(category)
    frame = catalogue[category]
    result = frame
    if only_priced:
        result = result[result['_price_numeric'].gt(0)]
    if max_price_myr is not None and max_price_myr > 0:
        result = result[result['_price_numeric'].gt(0) &
                        (result['_price_numeric'] * E.USD_TO_MYR <= max_price_myr)]
    if query.strip():
        terms = query.casefold().strip().split()
        fields = [c for c in frame if not c.startswith('_')]
        if len(result):
            searchable = result[fields].fillna('').astype(str).agg(' '.join, axis=1).str.casefold()
            for term in terms:
                searchable = searchable.str.contains(re.escape(term), regex=True, na=False)
                result = result.loc[searchable]
                searchable = searchable.loc[result.index]
    if attribute and attribute_query.strip():
        if attribute not in frame.columns or attribute.startswith('_'):
            raise ValueError('Unknown catalogue field')
        result = result[result[attribute].fillna('').astype(str).str.contains(
            re.escape(attribute_query.strip()), case=False, na=False, regex=True)]
    return result.sort_values('_price_numeric', ascending=True, na_position='last')


def product_to_addon(catalogue: Mapping[str, pd.DataFrame], category: str,
                     row_id: int) -> dict:
    if category not in ADDON_CATEGORIES:
        raise ValueError(f'{category} is not an optional add-on category; it belongs to the core PC catalogue')
    frame = catalogue[category]
    rows = frame[frame['_row_id'].eq(int(row_id))]
    if rows.empty:
        raise ValueError('Selected product no longer exists')
    row = rows.iloc[0]
    price = float(row['_price_numeric'])
    if not (0 < price < float('inf')):
        raise ValueError('This catalogue item has no usable price and cannot be added to a budgeted build')
    details = {k: (None if pd.isna(v) else v.item() if hasattr(v, 'item') else v)
               for k, v in row.items() if not k.startswith('_') and k != 'price'}
    spec = ', '.join(f'{key}: {value}' for key, value in details.items()
                     if key != 'name' and value is not None)
    return {
        'category': category, 'row_id': int(row_id),
        'name': str(row['name']), 'price_usd': price,
        'price_myr': price * E.USD_TO_MYR,
        'spec': spec[:1000], 'attributes': details,
    }


def cheapest_addon(catalogue: Mapping[str, pd.DataFrame], category: str) -> dict | None:
    if category not in ADDON_CATEGORIES or category not in catalogue:
        return None
    priced = catalogue[category][catalogue[category]['_price_numeric'].gt(0)]
    if priced.empty:
        return None
    row = priced.loc[priced['_price_numeric'].idxmin()]
    return product_to_addon(catalogue, category, int(row['_row_id']))



def suggested_addon(catalogue: Mapping[str, pd.DataFrame], category: str,
                    request_text: str = '') -> dict | None:
    """Lowest-priced *matching* add-on for a few explicit, verifiable criteria.

    Other specification requests can be filtered manually in Full Catalogue.
    If an explicit supported criterion has no priced match, do not choose an
    item that violates it merely to populate the build.
    """
    if category not in ADDON_CATEGORIES or category not in catalogue:
        return None
    frame = catalogue[category]
    candidate = frame[frame['_price_numeric'].gt(0)].copy()
    if candidate.empty:
        return None
    text = str(request_text or '').lower()
    # Apply only category-specific signals. Prevent e.g. a black PC case from
    # automatically imposing black headphones.
    phrase_group = ADDON_ALIASES.get(category, [])
    nearby = any(re.search(
        r'\b(?:' + re.escape(phrase) + r')\b.{0,18}\b(?:black|white|red|pink|blue)\b|'
        r'\b(?:black|white|red|pink|blue)\b.{0,18}\b' + re.escape(phrase) + r'\b', text)
        for phrase in phrase_group)
    if nearby and 'color' in candidate:
        color_match = re.search(r'\b(black|white|red|pink|blue)\b', text)
        if color_match:
            candidate = candidate[candidate['color'].fillna('').astype(str).str.contains(
                re.escape(color_match.group(1)), case=False, regex=True)]
    if category == 'headphones' and 'wireless' in candidate:
        if re.search(r'\bwireless\s+(?:headphones?|headsets?|earbuds?)\b|\b(?:headphones?|headsets?|earbuds?)\s+(?:wireless|bluetooth)\b', text):
            candidate = candidate[candidate['wireless'].astype(str).str.lower().eq('true')]
        elif re.search(r'\bwired\s+(?:headphones?|headsets?)\b', text):
            candidate = candidate[candidate['wireless'].astype(str).str.lower().eq('false')]
    if category == 'webcam' and 'resolutions' in candidate:
        m = re.search(r'\b(4k|2k|1080p|720p)\s+(?:webcam|web cam|camera)\b|\b(?:webcam|web cam)\s+(?:at\s+)?(4k|2k|1080p|720p)\b', text)
        if m:
            candidate = candidate[candidate['resolutions'].fillna('').astype(str).str.contains(m.group(1) or m.group(2), case=False, regex=False)]
    if category == 'case-fan' and 'size' in candidate:
        m = re.search(r'\b(80|92|120|140|200)\s*mm\s+(?:case\s+)?fans?\b|\b(?:case\s+)?fans?\s+(80|92|120|140|200)\s*mm\b', text)
        if m:
            candidate = candidate[pd.to_numeric(candidate['size'],errors='coerce').eq(int(m.group(1) or m.group(2)))]
    if category == 'wireless-network-card' and 'protocol' in candidate:
        m = re.search(r'\bwi[ -]?fi\s*(4|5|6e?|7)\b', text)
        if m:
            candidate = candidate[candidate['protocol'].fillna('').astype(str).str.lower().eq('wi-fi ' + m.group(1).upper())]
    if category == 'os':
        m = re.search(r'\bwindows\s*(10|11)\b', text)
        if m:
            candidate = candidate[candidate['name'].fillna('').astype(str).str.contains('Windows ' + m.group(1), case=False, regex=False)]
    if candidate.empty:
        return None
    row = candidate.loc[candidate['_price_numeric'].idxmin()]
    return product_to_addon(catalogue, category, int(row['_row_id']))


def recommend_with_addons(engine, confirmed: dict, addons: list[dict]):
    """Reserve budget for accessories *before* searching the PC itself.

    Returns (result, violations). The existing engine handles all compatibility
    checks for the 11 core categories. No unverified compatibility is asserted
    for external optional add-ons.
    """
    import advisor as A
    import copy
    addons = list(addons)
    if not addons:
        return A.recommend(engine, confirmed)
    for item in addons:
        if item['category'] not in ADDON_CATEGORIES or float(item['price_usd']) <= 0:
            raise ValueError('Only priced optional catalogue products can be attached')
    budget = float(confirmed['budget'])
    currency = str(confirmed.get('currency', 'MYR')).upper()
    addon_usd = sum(float(item['price_usd']) for item in addons)
    addon_in_currency = addon_usd if currency == 'USD' else addon_usd * E.USD_TO_MYR
    minimum_core_budget = 100 / E.USD_TO_MYR if currency == 'USD' else 100
    if budget - addon_in_currency < minimum_core_budget:
        return ({'ok': False, 'message': 'Optional accessories consume too much of the budget to build a PC. Remove accessories or raise the budget.',
                 'add_on_total_myr': addon_usd * E.USD_TO_MYR}, [])
    reduced = copy.deepcopy(confirmed)
    reduced['budget'] = budget - addon_in_currency
    result, violations = A.recommend(engine, reduced)
    if not result.get('ok'):
        result['message'] = 'After reserving the selected accessories, ' + result.get('message', 'the remaining PC budget is insufficient.')
        return result, violations
    result['items'] = list(result['items']) + [dict(item) for item in addons]
    result['total_usd'] = float(result['total_usd']) + addon_usd
    result['total_myr'] = float(result['total_usd']) * E.USD_TO_MYR
    result['budget_myr'] = budget * (E.USD_TO_MYR if currency == 'USD' else 1)
    result['left_myr'] = result['budget_myr'] - result['total_myr']
    result['budget_utilization_pct'] = 100 * result['total_myr'] / max(0.01, result['budget_myr'])
    result['add_on_total_myr'] = addon_usd * E.USD_TO_MYR
    result.setdefault('warnings', []).append(
        'Optional accessories were selected from the full source catalogue. Their electrical, fit, connector, OS and device compatibility are NOT verified by this prototype.')
    if result['total_myr'] > result['budget_myr'] + 1e-6:
        violations.append('optional add-ons exceeded total budget')
    return result, violations
