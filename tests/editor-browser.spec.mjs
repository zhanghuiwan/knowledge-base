import { test, expect } from '@playwright/test'
const token = 'github_pat_test_only'
const original = '# 原文章\n\n这里有中文。\n'
const sha = 'a'.repeat(40)
const nextSha = 'b'.repeat(40)
const commit = 'c'.repeat(40)
const base = 'http://127.0.0.1:4173/knowledge-base/'
async function setup(page, initialContent = original) {
  const state = { puts: [], status: 200, content: initialContent, sha }
  page.on('pageerror', error => console.error('Browser error:', error.message))
  page.on('requestfailed', request => console.error('Request failed:', request.url(), request.failure()?.errorText))
  await page.route('https://api.github.com/**', async route => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (request.method() === 'OPTIONS') return route.fulfill({status:204,headers:{'access-control-allow-origin':'*','access-control-allow-headers':'authorization,content-type,x-github-api-version,accept','access-control-allow-methods':'GET,PUT,OPTIONS'}})
    let data
    let status = 200
    if (path === '/user') data = {login:'zhanghuiwan'}
    else if (path === '/repos/zhanghuiwan/knowledge-base') data = {full_name:'zhanghuiwan/knowledge-base',permissions:{push:true}}
    else if (path === '/repos/zhanghuiwan/knowledge-base/contents/website/articles/deimv2/index.md') {
      if (request.method() === 'PUT') {
        state.puts.push({body:request.postDataJSON(),auth:request.headers().authorization})
        status = state.status
        data = status === 200 ? {content:{sha:nextSha},commit:{sha:commit}} : {}
        if (status === 200) { state.content = Buffer.from(request.postDataJSON().content,'base64').toString('utf8'); state.sha = nextSha }
      } else data = {type:'file',encoding:'base64',content:Buffer.from(state.content).toString('base64'),sha:state.sha}
    } else { status = 404; data = {} }
    await route.fulfill({status,json:data,headers:{'access-control-allow-origin':'*','access-control-allow-headers':'authorization,content-type,x-github-api-version,accept','access-control-allow-methods':'GET,PUT,OPTIONS'}})
  })
  await page.goto(base + 'articles/deimv2/')
  await expect(page.locator('.VPNavBar .kb-article-editor-entry')).toHaveCount(1)
  await expect(page.locator('.VPDoc .kb-article-editor-entry')).toHaveCount(0)
  await page.getByRole('button',{name:'网页内编辑'}).click()
  await expect(page.getByRole('dialog',{name:'Markdown 文章编辑器'})).toBeVisible({timeout:15000})
  await expect(page.locator(' .kb-editor-status')).toContainText('已加载最新版本',{timeout:15000})
  const expectedHeading = initialContent.split(/\r?\n/,1)[0].replace(/^#+\s*/, '')
  await expect(page.locator('.cm-content')).toContainText(expectedHeading,{timeout:15000})
  return state
}
async function authorize(page) {
  await page.getByRole('button',{name:'授权',exact:true}).click()
  await page.getByLabel('GitHub 细粒度访问令牌').fill(token)
  await page.getByRole('button',{name:'验证身份'}).click()
  await expect(page.getByText('已授权：zhanghuiwan')).toBeVisible()
}
async function edit(page, value) {
  const editor = page.locator('.cm-content')
  await editor.click()
  await editor.press('ControlOrMeta+a')
  await page.keyboard.insertText(value)
}
test('actual article route, native editor link, preview, authorization and save', async ({page}) => {
  const state = await setup(page)
  await expect(page.getByRole('dialog').getByRole('link',{name:'GitHub'})).toHaveAttribute('href','https://github.com/zhanghuiwan/knowledge-base/edit/main/website/articles/deimv2/index.md')
  const source = '# 修改后的文章 🌱\n\n$$x^2$$\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n~~~mermaid\nflowchart TD\n A --> B\n~~~\n'
  await edit(page,source)
  await expect(page.locator('.kb-editor-preview h1')).toHaveText('修改后的文章 🌱')
  await expect(page.locator('.kb-editor-preview table')).toBeVisible()
  await expect(page.locator('.kb-editor-preview .katex').first()).toBeVisible()
  await expect(page.locator('.kb-editor-preview pre.mermaid[data-mermaid-state="done"] svg')).toBeVisible({timeout:20000})
  await expect(page.locator('.kb-editor-header')).toContainText('GitHub')
  await expect(page.locator('.kb-editor-statusbar')).toHaveCount(0)
  await expect(page.locator('.kb-editor-footer')).toHaveCount(0)
  await expect(page.locator('.kb-editor-pane-heading')).toHaveCount(0)
  await authorize(page)
  expect(state.puts).toHaveLength(0)
  await page.getByRole('button',{name:'保存',exact:true}).click()
  await expect(page.getByRole('link',{name:'查看 Commit'})).toHaveAttribute('href','https://github.com/zhanghuiwan/knowledge-base/commit/'+commit)
  expect(state.puts).toHaveLength(1)
  expect(state.puts[0].auth).toBe('Bearer '+token)
  expect(state.puts[0].body.sha).toBe(sha)
  expect(state.puts[0].body.branch).toBe('main')
  expect(Buffer.from(state.puts[0].body.content,'base64').toString('utf8')).toBe(source)
  await expect(page.getByText('未保存',{exact:true})).toHaveCount(0)
  expect(await page.evaluate(t => Object.values(localStorage).concat(Object.values(sessionStorage)).some(v=>v.includes(t)),token)).toBe(false)
  await page.reload()
  await page.getByRole('button',{name:'网页内编辑'}).click()
  await expect(page.getByText('未授权')).toBeVisible()
})
test('conflict and expired token keep unsaved text, reload asks before discard', async ({page}) => {
  const state = await setup(page)
  await authorize(page)
  await edit(page,'# 不可丢失的修改\n')
  state.status=409
  await page.getByRole('button',{name:'保存',exact:true}).click()
  await expect(page.getByText(/文件版本冲突/)).toBeVisible()
  await expect(page.locator('.cm-content')).toContainText('不可丢失的修改')
  await expect(page.getByText('未保存',{exact:true})).toBeVisible()
  state.status=401
  await page.getByRole('button',{name:'保存',exact:true}).click()
  await expect(page.getByText(/令牌无效或已过期/)).toBeVisible()
  await expect(page.getByText('未授权')).toBeVisible()
  page.once('dialog',d=>d.dismiss())
  await page.getByRole('button',{name:'重载'}).click()
  await expect(page.locator('.cm-content')).toContainText('不可丢失的修改')
})
test('mobile source and preview tabs, no editor on article overview', async ({page}) => {
  await page.setViewportSize({width:390,height:844})
  await setup(page)
  await page.getByRole('button',{name:'授权',exact:true}).click()
  const authPopover = page.locator('.kb-editor-auth-popover')
  await expect(authPopover).toBeVisible()
  await expect(page.getByLabel('GitHub 细粒度访问令牌')).toBeVisible()
  const authBox = await authPopover.boundingBox()
  expect(authBox).not.toBeNull()
  expect(authBox.y).toBeGreaterThanOrEqual(0)
  expect(authBox.y + authBox.height).toBeLessThan(844)
  await page.getByRole('button',{name:'取消',exact:true}).click()
  await page.getByRole('button',{name:'预览',exact:true}).click()
  await expect(page.locator('.kb-editor-preview h1')).toHaveText('原文章')
  await expect(page.locator('.cm-content')).not.toBeVisible()
  await page.getByRole('button',{name:'关闭编辑器'}).click()
  await page.goto(base+'articles/')
  await expect(page.getByRole('button',{name:'网页内编辑'})).toHaveCount(0)
})

test('article Mermaid charts render on direct load and client-side navigation', async ({page}) => {
  page.on('pageerror', error => console.error('Browser error:', error.message))
  for (const [slug,count] of [['deimv2',0],['dinov3',27],['yolo11-yolo26',17],['rf-detr',17],['yolo11',13],['yolov1',5],['yolov2',5],['zgcm-1',4]]) {
    await page.goto(base + 'articles/' + slug + '/')
    await expect(page.getByRole('button',{name:'网页内编辑'})).toBeEnabled()
    const diagrams = page.locator('.VPDoc .vp-doc pre.mermaid')
    await expect(diagrams).toHaveCount(count)
    await expect(page.locator('.VPDoc .vp-doc pre.mermaid[data-mermaid-state="done"] svg')).toHaveCount(count,{timeout:35000})
    await expect(page.locator('.VPDoc .vp-doc pre.mermaid[data-mermaid-state="error"]')).toHaveCount(0)
  }
  await page.locator('.VPSidebar').getByRole('link',{name:'DEIMv2',exact:true}).click()
  await expect(page.locator('.VPDoc .vp-doc pre.mermaid[data-mermaid-state="done"] svg')).toHaveCount(6,{timeout:35000})
})



test('DEIMv2 architecture SVG diagrams load', async ({page}) => {
  await page.goto(base + 'articles/deimv2/')
  const diagrams = page.locator('.VPDoc .vp-doc img[src*="/articles/deimv2/assets/"]')
  await expect(diagrams).toHaveCount(11)
  await expect.poll(() => diagrams.evaluateAll(images =>
    images.every(image => image.complete && image.naturalWidth > 0)
  )).toBe(true)
})


test('source and preview panes synchronize scrolling in both directions', async ({page}) => {
  const fence = String.fromCharCode(96).repeat(3)
  const longMarkdown = [
    '# Scroll sync test',
    '',
    ...Array.from({length: 70}, (_, i) => [
      '## Section ' + (i + 1),
      '',
      'This is a paragraph used to verify source-to-preview position mapping. It contains enough text to create a readable block.',
      '',
      'This is another paragraph to make the preview longer and create independent scroll positions.',
      fence + 'text',
      'Line one',
      'Line two',
      'Line three',
      fence,
      ''
    ]).flat()
  ].join(String.fromCharCode(10))
  await setup(page, longMarkdown)
  const sourceScroller = page.locator('.cm-scroller')
  const preview = page.locator('.kb-editor-preview')
  await expect(sourceScroller).toBeVisible()
  await expect(preview).toBeVisible()
  await sourceScroller.evaluate(element => {
    element.scrollTop = element.scrollHeight * 0.48
    element.dispatchEvent(new Event('scroll'))
  })
  await expect.poll(() => preview.evaluate(element => element.scrollTop)).toBeGreaterThan(200)
  await preview.evaluate(element => {
    element.scrollTop = element.scrollHeight * 0.78
    element.dispatchEvent(new Event('scroll'))
  })
  await expect.poll(() => sourceScroller.evaluate(element => element.scrollTop)).toBeGreaterThan(200)
})

test('mouse-wheel scrolling stays at the selected article position after the wheel stops', async ({page}) => {
  const fence = String.fromCharCode(96).repeat(3)
  const longMarkdown = [
    '# Wheel stability test',
    '',
    ...Array.from({length: 70}, (_, i) => [
      '## Section ' + (i + 1),
      '',
      'This paragraph provides enough rendered height to exercise scrolling and source-preview alignment.',
      '',
      'A second paragraph makes the document long enough to reproduce delayed scroll feedback.',
      fence + 'text',
      'Line one',
      'Line two',
      'Line three',
      fence,
      ''
    ]).flat()
  ].join(String.fromCharCode(10))
  await setup(page, longMarkdown)
  const source = page.locator('.cm-scroller')
  const preview = page.locator('.kb-editor-preview')

  async function wheelDown(locator) {
    const bounds = await locator.boundingBox()
    expect(bounds).not.toBeNull()
    await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2)
    await page.mouse.wheel(0, 1100)
  }

  async function assertScrollSettlesAwayFromTop(first, second) {
    await expect.poll(() => first.evaluate(element => element.scrollTop)).toBeGreaterThan(200)
    await expect.poll(() => second.evaluate(element => element.scrollTop)).toBeGreaterThan(200)
    await page.waitForTimeout(900)
    const firstBefore = await first.evaluate(element => element.scrollTop)
    const secondBefore = await second.evaluate(element => element.scrollTop)
    await page.waitForTimeout(350)
    const firstAfter = await first.evaluate(element => element.scrollTop)
    const secondAfter = await second.evaluate(element => element.scrollTop)
    expect(firstAfter).toBeGreaterThan(200)
    expect(secondAfter).toBeGreaterThan(200)
    expect(Math.abs(firstAfter - firstBefore)).toBeLessThan(8)
    expect(Math.abs(secondAfter - secondBefore)).toBeLessThan(8)
  }

  await wheelDown(source)
  await assertScrollSettlesAwayFromTop(source, preview)

  await wheelDown(preview)
  await assertScrollSettlesAwayFromTop(preview, source)
})
