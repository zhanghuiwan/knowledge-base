# Knowledge Base Inline Editor Worker

This Worker is the private write gateway for the embedded Markdown editor. The public VitePress site remains static; the Worker exchanges a GitHub OAuth authorization code server-side and commits only article Markdown files.

## Security model

- Only the GitHub account configured by `GITHUB_ALLOWED_USER` can sign in.
- The GitHub OAuth token never enters browser JavaScript. The Worker wraps it in a short-lived AES-GCM encrypted session token; the browser keeps that opaque token in memory only.
- API CORS is restricted to the exact GitHub Pages origin.
- Read/write API paths are restricted to `website/articles/<slug>/index.md`.
- Writes use the GitHub Contents API with the SHA loaded when the editor opened the article. A stale SHA returns a conflict instead of overwriting newer content.
- The OAuth app requests `public_repo`, because this repository is public. The Worker still restricts every operation to this one repository and the configured user.

## 1. Deploy the Worker once

Install Node.js 20+ and authenticate Wrangler:

```bash
npx wrangler@latest login
npx wrangler@latest deploy --config services/editor-worker/wrangler.toml
```

The initial deployment does not need secrets. It creates a Worker URL in this form:

```text
https://knowledge-base-editor.<your-cloudflare-subdomain>.workers.dev
```

Keep this URL. The `/health` endpoint should already return a healthy response.

## 2. Create a GitHub OAuth App

Open GitHub → Settings → Developer settings → OAuth Apps → New OAuth App.

Use:

- Application name: `Knowledge Base Editor`
- Homepage URL: `https://zhanghuiwan.github.io/knowledge-base/`
- Authorization callback URL: `https://<your-worker-subdomain>.workers.dev/auth/callback`

Copy the Client ID and generate a Client Secret. Do not commit either value.

## 3. Configure Worker secrets

There are two ways to do this.

### Option A: GitHub Actions (recommended)

Add these repository secrets under GitHub → Repository Settings → Secrets and variables → Actions:

- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_ACCOUNT_ID`
- `GITHUB_OAUTH_CLIENT_ID`
- `GITHUB_OAUTH_CLIENT_SECRET`
- `EDITOR_SESSION_SECRET`

The Cloudflare API token needs permission to deploy Workers. For `EDITOR_SESSION_SECRET`, generate a random value locally, for example:

```bash
openssl rand -base64 48
```

Then open the repository Actions tab and manually run **Deploy Article Editor Worker**. The workflow deploys the Worker and uploads the three Worker secrets to Cloudflare. Secret values are not written to the repository.

### Option B: Wrangler CLI

Run these commands from the repository root, entering each value when prompted:

```bash
npx wrangler@latest secret put GITHUB_OAUTH_CLIENT_ID --config services/editor-worker/wrangler.toml
npx wrangler@latest secret put GITHUB_OAUTH_CLIENT_SECRET --config services/editor-worker/wrangler.toml
npx wrangler@latest secret put SESSION_SECRET --config services/editor-worker/wrangler.toml
```

Never paste secrets into the repository, website config, issue, or chat.

## 4. Connect the website

Edit `website/.vitepress/theme/editor-config.ts` and set the Worker URL:

```ts
export const EDITOR_API_BASE = 'https://knowledge-base-editor.<your-cloudflare-subdomain>.workers.dev'
```

Commit and push this one-line configuration change. GitHub Actions will rebuild the Pages site.

Check the Worker:

```bash
curl https://<your-worker-subdomain>.workers.dev/health
```

It should return `{"ok":true,"service":"knowledge-base-editor"}`.

## 5. Test the editor

1. Open any article on the knowledge-base website.
2. Click **网页内编辑**.
3. Click **登录 GitHub** and authorize with the allowed account `zhanghuiwan`.
4. Edit a short sentence and save.
5. Confirm a commit appears in `zhanghuiwan/knowledge-base`, then wait for the Pages deployment.

The GitHub-native **在 GitHub 上编辑本文** link remains available independently of the Worker.

## Local checks

```bash
npm run test:editor
npm run build
```

## Operational notes

- The Worker writes directly to the configured `main` branch, so the existing GitHub Actions Pages deployment runs after each successful save.
- Session tokens expire after eight hours and are not persisted in localStorage or sessionStorage.
- If GitHub reports a stale file SHA, reload the latest version and re-apply the intended change.
- If the Worker is unavailable or not configured, use the GitHub-native edit link. The embedded editor remains available for preview and Markdown download.
