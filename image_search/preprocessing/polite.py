"""Polite access to Wikipedia/Wikimedia: robots.txt check, 1 request per second, contact in the User-Agent."""
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

CONTACT = 'cambodiascholarshipportal.csp@gmail.com'
USER_AGENT = f'IRMovieSearch/1.0 ({CONTACT}) student course project'
DELAY = 1.0

session = requests.Session()
session.headers['User-Agent'] = USER_AGENT
_robots = {}


def _check_contact():
    if not CONTACT:
        raise RuntimeError('Set CONTACT in image_search/preprocessing/polite.py to the team email or GitHub URL first.')


def allowed(url):
    p = urlparse(url)
    host = f'{p.scheme}://{p.netloc}'
    if host not in _robots:
        rp = RobotFileParser()
        r = session.get(host + '/robots.txt', timeout=30)
        rp.parse(r.text.splitlines() if r.ok else [])
        _robots[host] = rp
    return _robots[host].can_fetch(USER_AGENT, url)


def get(url, retries=3):
    _check_contact()
    if not allowed(url):
        return None, 'blocked_by_robots'
    reason = 'unknown'
    for _ in range(retries):
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException as e:
            reason = f'error_{type(e).__name__}'
            time.sleep(10)
            continue
        time.sleep(DELAY)
        if r.status_code in (429, 503):
            wait = r.headers.get('Retry-After', '30')
            time.sleep(int(wait) if wait.isdigit() else 30)
            reason = f'http_{r.status_code}'
            continue
        return (r, 'ok') if r.ok else (None, f'http_{r.status_code}')
    return None, reason
