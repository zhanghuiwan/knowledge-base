const API_VERSION = '2022-11-28';
const SESSION_TTL_SECONDS = 8 * 60 * 60;
const ARTICLE_PATH_PATTERN = /^website\/articles\/[a-z0-9]+(?:-[a-z0-9]+)*\/index\.md$/;

function json(data, status = 200, headers = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...headers
    }
  });
}

function base64UrlEncode(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function base64UrlDecode(value) {
  const normalized = value.replace(/-/g, '+').replace(/_/g, '/');
  const padded = normalized + '='.repeat((4 - normalized.length % 4) % 4);
  const binary = atob(padded);
  return Uint8Array.from(binary, (char) => char.charCodeAt(0));
}

function encodeUtf8Base64(value) {
  const bytes = new TextEncoder().encode(value);
  return base64UrlEncode(bytes);
}

function decodeUtf8Base64(value) {
  return new TextDecoder().decode(base64UrlDecode(value));
}

function getCookie(request, name) {
  const cookieHeader = request.headers.get('Cookie') || '';
  const prefix = name + '=';
  const part = cookieHeader.split(';').map((item) => item.trim()).find((item) => item.startsWith(prefix));
  return part ? decodeURIComponent(part.slice(prefix.length)) : null;
}

function siteOrigin(env) {
  return new URL(env.SITE_URL).origin;
}

function corsHeaders(request, env) {
  const origin = request.headers.get('Origin');
  if (!origin || origin !== siteOrigin(env)) return null;
  return {
    'Access-Control-Allow-Origin': origin,
    'Access-Control-Allow-Methods': 'GET, PUT, OPTIONS',
    'Access-Control-Allow-Headers': 'Authorization, Content-Type',
    'Access-Control-Max-Age': '86400',
    'Vary': 'Origin'
  };
}

function withCors(response, request, env) {
  const headers = corsHeaders(request, env);
  if (!headers) return json({ error: 'origin_forbidden' }, 403);
  const merged = new Headers(response.headers);
  for (const [key, value] of Object.entries(headers)) merged.set(key, value);
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers: merged
  });
}

export function isAllowedArticlePath(path) {
  return typeof path === 'string' &&
    !path.includes('..') &&
    !path.includes('\\') &&
    ARTICLE_PATH_PATTERN.test(path);
}

function getBearerToken(request) {
  const value = request.headers.get('Authorization') || '';
  const match = value.match(/^Bearer\s+([A-Za-z0-9_-]+)$/i);
  return match ? match[1] : null;
}

async function getEncryptionKey(secret) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(secret));
  return crypto.subtle.importKey('raw', digest, { name: 'AES-GCM' }, false, ['encrypt', 'decrypt']);
}

export async function createSessionToken(accessToken, login, secret, now = Date.now()) {
  const key = await getEncryptionKey(secret);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const payload = {
    accessToken,
    login,
    exp: Math.floor(now / 1000) + SESSION_TTL_SECONDS
  };
  const encrypted = await crypto.subtle.encrypt(
    { name: 'AES-GCM', iv },
    key,
    new TextEncoder().encode(JSON.stringify(payload))
  );
  const combined = new Uint8Array(iv.length + encrypted.byteLength);
  combined.set(iv, 0);
  combined.set(new Uint8Array(encrypted), iv.length);
  return base64UrlEncode(combined);
}

export async function readSessionToken(value, secret, now = Date.now()) {
  try {
    const combined = base64UrlDecode(value);
    if (combined.length <= 12) return null;
    const iv = combined.slice(0, 12);
    const ciphertext = combined.slice(12);
    const key = await getEncryptionKey(secret);
    const decrypted = await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, key, ciphertext);
    const payload = JSON.parse(new TextDecoder().decode(decrypted));
    if (!payload.accessToken || !payload.login || payload.exp <= Math.floor(now / 1000)) return null;
    return payload;
  } catch {
    return null;
  }
}

async function authenticatedSession(request, env) {
  const token = getBearerToken(request);
  if (!token) return null;
  const session = await readSessionToken(token, env.SESSION_SECRET);
  if (!session) return null;
  if (session.login.toLowerCase() !== env.GITHUB_ALLOWED_USER.toLowerCase()) return null;
  return session;
}

function githubHeaders(accessToken) {
  return {
    Authorization: 'Bearer ' + accessToken,
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': API_VERSION,
    'User-Agent': 'knowledge-base-inline-editor'
  };
}

function githubContentUrl(path, env) {
  const encodedPath = path.split('/').map(encodeURIComponent).join('/');
  return 'https://api.github.com/repos/' + env.GITHUB_OWNER + '/' + env.GITHUB_REPO +
    '/contents/' + encodedPath + '?ref=' + encodeURIComponent(env.GITHUB_BRANCH || 'main');
}

function decodeGitHubContent(value) {
  const binary = atob(value.replace(/\s/g, ''));
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

function encodeGitHubContent(value) {
  const bytes = new TextEncoder().encode(value);
  let binary = '';
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

async function handleArticleGet(request, env) {
  const url = new URL(request.url);
  const path = url.searchParams.get('path') || '';
  if (!isAllowedArticlePath(path)) return json({ error: 'invalid_article_path' }, 400);

  const session = await authenticatedSession(request, env);
  if (!session) return json({ error: 'unauthorized' }, 401);

  const response = await fetch(githubContentUrl(path, env), {
    headers: githubHeaders(session.accessToken)
  });
  const data = await response.json();
  if (!response.ok) {
    return json({ error: 'github_read_failed', status: response.status }, response.status === 404 ? 404 : 502);
  }
  return json({
    path,
    sha: data.sha,
    content: decodeGitHubContent(data.content)
  });
}

async function handleArticlePut(request, env) {
  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'invalid_json' }, 400);
  }

  const path = body.path || '';
  if (!isAllowedArticlePath(path)) return json({ error: 'invalid_article_path' }, 400);
  if (typeof body.content !== 'string' || body.content.length > 1_500_000) {
    return json({ error: 'invalid_content' }, 400);
  }
  if (typeof body.sha !== 'string' || !/^[a-f0-9]{40}$/i.test(body.sha)) {
    return json({ error: 'invalid_sha' }, 400);
  }

  const session = await authenticatedSession(request, env);
  if (!session) return json({ error: 'unauthorized' }, 401);

  const slug = path.split('/')[2];
  const message = typeof body.message === 'string' && body.message.trim()
    ? body.message.trim().slice(0, 120)
    : 'docs: update ' + slug;

  const response = await fetch(
    'https://api.github.com/repos/' + env.GITHUB_OWNER + '/' + env.GITHUB_REPO +
      '/contents/' + path.split('/').map(encodeURIComponent).join('/'),
    {
      method: 'PUT',
      headers: {
        ...githubHeaders(session.accessToken),
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        message,
        content: encodeGitHubContent(body.content),
        sha: body.sha,
        branch: env.GITHUB_BRANCH || 'main'
      })
    }
  );

  const data = await response.json();
  if (response.status === 409 || response.status === 422) {
    return json({ error: 'conflict', message: 'The article changed on GitHub after it was opened.' }, 409);
  }
  if (response.status === 401) return json({ error: 'github_authorization_expired' }, 401);
  if (!response.ok) return json({ error: 'github_write_failed', status: response.status }, 502);

  return json({
    ok: true,
    commit: {
      sha: data.commit && data.commit.sha,
      url: data.commit && data.commit.html_url
    },
    content: { sha: data.content && data.content.sha }
  });
}

function htmlError(message, status = 400) {
  return new Response(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>GitHub 授权失败</title>' +
    '<body style="font:16px system-ui;padding:40px;max-width:680px;margin:auto">' +
    '<h1>无法完成 GitHub 授权</h1><p>' + message + '</p><p>请关闭此窗口并返回知识库重试。</p></body></html>',
    {
      status,
      headers: {
        'Content-Type': 'text/html; charset=utf-8',
        'Cache-Control': 'no-store',
        'Referrer-Policy': 'no-referrer',
        'X-Content-Type-Options': 'nosniff'
      }
    }
  );
}

async function startOAuth(request, env) {
  const url = new URL(request.url);
  const clientId = env.GITHUB_OAUTH_CLIENT_ID;
  if (!clientId || !env.GITHUB_OAUTH_CLIENT_SECRET || !env.SESSION_SECRET) {
    return htmlError('编辑服务尚未完成 OAuth 配置。');
  }

  const returnTo = url.searchParams.get('return_to') || '/articles/';
  if (!returnTo.startsWith('/articles/') || returnTo.includes('..') || returnTo.includes('://')) {
    return htmlError('无效的返回页面。');
  }

  const state = base64UrlEncode(crypto.getRandomValues(new Uint8Array(24)));
  const statePayload = encodeUtf8Base64(JSON.stringify({ state, returnTo }));
  const redirectUri = new URL('/auth/callback', url.origin).toString();
  const authorizeUrl = new URL('https://github.com/login/oauth/authorize');
  authorizeUrl.searchParams.set('client_id', clientId);
  authorizeUrl.searchParams.set('redirect_uri', redirectUri);
  authorizeUrl.searchParams.set('scope', 'public_repo');
  authorizeUrl.searchParams.set('state', state);

  return new Response(null, {
    status: 302,
    headers: {
      Location: authorizeUrl.toString(),
      'Set-Cookie': 'kb_editor_oauth_state=' + encodeURIComponent(statePayload) +
        '; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=600',
      'Cache-Control': 'no-store'
    }
  });
}

async function finishOAuth(request, env) {
  const url = new URL(request.url);
  const cookie = getCookie(request, 'kb_editor_oauth_state');
  const clearCookie = 'kb_editor_oauth_state=; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=0';
  if (!cookie) return htmlError('授权状态已失效，请返回文章页重新登录。');

  let statePayload;
  try {
    statePayload = JSON.parse(decodeUtf8Base64(cookie));
  } catch {
    return htmlError('授权状态无效，请重新登录。');
  }
  if (!statePayload.state || statePayload.state !== url.searchParams.get('state')) {
    return new Response(htmlError('授权校验失败，请重新登录。').body, {
      status: 400,
      headers: { 'Content-Type': 'text/html; charset=utf-8', 'Set-Cookie': clearCookie, 'Cache-Control': 'no-store' }
    });
  }

  if (url.searchParams.has('error')) return htmlError('GitHub 未授予编辑权限。');

  const tokenResponse = await fetch('https://github.com/login/oauth/access_token', {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify({
      client_id: env.GITHUB_OAUTH_CLIENT_ID,
      client_secret: env.GITHUB_OAUTH_CLIENT_SECRET,
      code: url.searchParams.get('code'),
      redirect_uri: new URL('/auth/callback', url.origin).toString()
    })
  });
  const tokenData = await tokenResponse.json();
  if (!tokenResponse.ok || !tokenData.access_token) {
    return htmlError('GitHub Token 交换失败，请稍后重试。');
  }

  const userResponse = await fetch('https://api.github.com/user', {
    headers: githubHeaders(tokenData.access_token)
  });
  const user = await userResponse.json();
  if (!userResponse.ok || !user.login) return htmlError('无法读取 GitHub 用户身份。');
  if (user.login.toLowerCase() !== env.GITHUB_ALLOWED_USER.toLowerCase()) {
    return htmlError('当前 GitHub 账号没有知识库编辑权限。');
  }

  const sessionToken = await createSessionToken(
    tokenData.access_token,
    user.login,
    env.SESSION_SECRET
  );
  const message = {
    type: 'knowledge-base-editor-auth',
    token: sessionToken,
    login: user.login,
    returnTo: statePayload.returnTo
  };
  const origin = siteOrigin(env);
  const fallbackUrl = env.SITE_URL.replace(/\/+$/, '') + statePayload.returnTo;
  const script = 'const payload=' + JSON.stringify(message).replace(/</g, '\\u003c') + ';' +
    'if(window.opener){window.opener.postMessage(payload,' + JSON.stringify(origin) + ');window.close();}' +
    'else{window.location.replace(' + JSON.stringify(fallbackUrl) +
    ' + "#editor_token=" + encodeURIComponent(payload.token));}';
  const html = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>授权完成</title>' +
    '<body style="font:16px system-ui;padding:40px;text-align:center"><p>GitHub 授权成功，正在返回知识库…</p>' +
    '<script>' + script + '</script></body></html>';

  return new Response(html, {
    status: 200,
    headers: {
      'Content-Type': 'text/html; charset=utf-8',
      'Set-Cookie': clearCookie,
      'Cache-Control': 'no-store',
      'Referrer-Policy': 'no-referrer',
      'X-Content-Type-Options': 'nosniff',
      'Content-Security-Policy': "default-src 'none'; script-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"
    }
  });
}

export async function handleRequest(request, env) {
  const url = new URL(request.url);

  if (url.pathname === '/health' && request.method === 'GET') {
    return json({ ok: true, service: 'knowledge-base-editor' });
  }
  if (url.pathname === '/auth/login' && request.method === 'GET') return startOAuth(request, env);
  if (url.pathname === '/auth/callback' && request.method === 'GET') return finishOAuth(request, env);

  if (url.pathname.startsWith('/api/')) {
    const cors = corsHeaders(request, env);
    if (!cors) return json({ error: 'origin_forbidden' }, 403);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });

    let response;
    if (url.pathname === '/api/article' && request.method === 'GET') {
      response = await handleArticleGet(request, env);
    } else if (url.pathname === '/api/article' && request.method === 'PUT') {
      response = await handleArticlePut(request, env);
    } else if (url.pathname === '/api/me' && request.method === 'GET') {
      const session = await authenticatedSession(request, env);
      response = session
        ? json({ login: session.login, repository: env.GITHUB_OWNER + '/' + env.GITHUB_REPO })
        : json({ error: 'unauthorized' }, 401);
    } else {
      response = json({ error: 'not_found' }, 404);
    }
    return withCors(response, request, env);
  }

  return json({ error: 'not_found' }, 404);
}

export default {
  fetch(request, env) {
    return handleRequest(request, env);
  }
};
