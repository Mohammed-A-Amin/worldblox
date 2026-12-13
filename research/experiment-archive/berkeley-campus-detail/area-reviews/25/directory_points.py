"""Resolve the public campus directory's location links into point-control records."""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError, run

from bs4 import BeautifulSoup

URL = 'https://www.berkeley.edu/map/'
OUTPUT = Path(__file__).resolve().parent
COORDINATES = re.compile(rb'https://www.google.com/maps/\?q=(-?\d+\.\d+),(-?\d+\.\d+)')


def main(cache):
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(url):
        path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.html')
        if not path.exists():
            path.write_bytes(run(["curl", "-fLsS", "--max-time", "12", url], check=True, capture_output=True).stdout)
        return path.read_bytes()

    directory = BeautifulSoup(fetch(URL), 'html.parser')
    items = [(item.get_text(' ', strip=True), item['href'])
             for item in directory.select('.map__listing__item__name a[href]')]

    def locate(item):
        title, page = item
        try:
            body = fetch(page)
        except (CalledProcessError, OSError, ValueError) as error:
            return {'title': title, 'page': page, 'error': str(error)}
        found = COORDINATES.search(body)
        item_photo = BeautifulSoup(body, 'html.parser').select_one('meta[property="og:image"]')
        return {
            'title': title, 'page': page, 'source_sha256': hashlib.sha256(body).hexdigest(),
            'lat_lon': [float(value) for value in found.groups()] if found else None,
            'photo': item_photo.get('content') if item_photo else None,
        }

    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(locate, items))
    (OUTPUT / 'directory-points.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    main(parser.parse_args().cache)
