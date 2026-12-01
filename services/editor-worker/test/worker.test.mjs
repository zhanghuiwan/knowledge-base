import test from 'node:test';
import assert from 'node:assert/strict';
import { createSessionToken, readSessionToken, isAllowedArticlePath, handleRequest } from '../src/index.js';

const secret = 'test-session-secret-that-is-long-enough-for-unit-tests';

test('only article index markdown paths are editable', () => {
  assert.equal(isAllowedArticlePath('website/articles/deimv2/index.md'), true);
  assert.equal(isAllowedArticlePath('website/articles/yolo11-yolo26/index.md'), true);
  assert.equal(isAllowedArticlePath('README.md'), false);
  assert.equal(isAllowedArticlePath('website/articles/deimv2/other.md'), false);
  assert.equal(isAllowedArticlePath('website/articles/../README.md'), false);
  assert.equal(isAllowedArticlePath('website/articles/deimv2/assets/image.png'), false);
});

test('session tokens are encrypted, readable, and expire', async () => {
  const now = 1_800_000_000_000;
  const token = await createSessionToken('github-token', 'zhanghuiwan', secret, now);
  assert.equal(typeof token, 'string');
  assert.equal(token.includes('github-token'), false);
  const session = await readSessionToken(token, secret, now);
  assert.equal(session.accessToken, 'github-token');
  assert.equal(session.login, 'zhanghuiwan');
  assert.equal(await readSessionToken(token, secret, now + 9 * 60 * 60 * 1000), null);
  assert.equal(await readSessionToken(token + 'tampered', secret, now), null);
});

test('API rejects an unapproved origin', async () => {
  const request = new Request('https://editor.example.workers.dev/api/me', {
    headers: { Origin: 'https://attacker.example' }
  });
  const response = await handleRequest(request, {
    SITE_URL: 'https://zhanghuiwan.github.io/knowledge-base',
    GITHUB_ALLOWED_USER: 'zhanghuiwan'
  });
  assert.equal(response.status, 403);
  assert.deepEqual(await response.json(), { error: 'origin_forbidden' });
});

test('API requires a session before reading an article', async () => {
  const request = new Request(
    'https://editor.example.workers.dev/api/article?path=website%2Farticles%2Fdeimv2%2Findex.md',
    { headers: { Origin: 'https://zhanghuiwan.github.io' } }
  );
  const response = await handleRequest(request, {
    SITE_URL: 'https://zhanghuiwan.github.io/knowledge-base',
    GITHUB_ALLOWED_USER: 'zhanghuiwan',
    SESSION_SECRET: secret
  });
  assert.equal(response.status, 401);
});

test('API refuses paths outside the article directory', async () => {
  const request = new Request(
    'https://editor.example.workers.dev/api/article?path=README.md',
    { headers: { Origin: 'https://zhanghuiwan.github.io' } }
  );
  const response = await handleRequest(request, {
    SITE_URL: 'https://zhanghuiwan.github.io/knowledge-base',
    GITHUB_ALLOWED_USER: 'zhanghuiwan',
    SESSION_SECRET: secret
  });
  assert.equal(response.status, 400);
});
