import { edThreadWebUrl, type EdRegion } from '../../shared/ed-discussion'

export interface EdUser {
  id?: number
  name?: string
  course_role?: string
}

export interface EdComment {
  id: number
  user_id?: number
  user?: EdUser
  type?: string
  content?: string
  document?: string
  is_endorsed?: boolean
  created_at?: string
  updated_at?: string
  comments?: EdComment[]
}

export interface EdThread {
  id: number
  number: number
  title: string
  category?: string
  subcategory?: string
  subsubcategory?: string
  type?: string
  content?: string
  document?: string
  is_answered?: boolean
  is_staff_answered?: boolean
  is_student_answered?: boolean
  endorsed_answer_count?: number
  answers?: EdComment[]
  comments?: EdComment[]
  created_at?: string
  updated_at?: string
  user?: EdUser
}

function decodeXmlEntities(value: string): string {
  return value
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&nbsp;/g, ' ')
    .replace(/&#(\d+);/g, (_match, dec) => String.fromCharCode(Number(dec)))
    .replace(/&#x([0-9a-f]+);/gi, (_match, hex) => String.fromCharCode(parseInt(hex, 16)))
    .replace(/&amp;/g, '&')
}

function convertListXml(xml: string): string {
  return xml.replace(/<list\b([^>]*)>([\s\S]*?)<\/list>/gi, (_match, attrs: string, inner: string) => {
    const ordered = /style\s*=\s*["']ordered["']/i.test(attrs)
    let index = 0
    const items = inner.replace(/<list-item\b[^>]*>([\s\S]*?)<\/list-item>/gi, (_itemMatch, itemBody: string) => {
      index += 1
      const prefix = ordered ? `${index}. ` : '- '
      const cleaned = edXmlToMarkdown(itemBody).replace(/\n{2,}/g, '\n').trim()
      return cleaned ? `${prefix}${cleaned.replace(/\n/g, '\n  ')}\n` : ''
    })
    return `\n${items}\n`
  })
}

/**
 * Convert Ed Discussion XML content into clean Markdown.
 * Falls back to plain-text `document` if XML is absent or empty.
 */
export function edXmlToMarkdown(xmlOrText?: string, fallbackDocument?: string): string {
  const raw = (xmlOrText || '').trim()
  if (!raw) {
    return (fallbackDocument || '').trim()
  }

  if (!raw.includes('<')) {
    return decodeXmlEntities(raw).trim()
  }

  let text = raw
  text = text.replace(/<\/?document\b[^>]*>/gi, '')
  text = text.replace(/<code-block\b([^>]*)>([\s\S]*?)<\/code-block>/gi, (_m, attrs: string, code: string) => {
    const langMatch = attrs.match(/language\s*=\s*["']([^"']*)["']/i)
    const lang = langMatch?.[1] || ''
    return `\n\`\`\`${lang}\n${decodeXmlEntities(code).trim()}\n\`\`\`\n\n`
  })
  text = text.replace(/<pre\b[^>]*>([\s\S]*?)<\/pre>/gi, (_m, code: string) => {
    return `\n\`\`\`\n${decodeXmlEntities(code).trim()}\n\`\`\`\n\n`
  })

  // Handle nested or flat lists before paragraphs
  for (let pass = 0; pass < 3 && /<list\b/i.test(text); pass += 1) {
    text = convertListXml(text)
  }

  text = text.replace(/<heading\b([^>]*)>([\s\S]*?)<\/heading>/gi, (_m, attrs: string, inner: string) => {
    const levelMatch = attrs.match(/level\s*=\s*["']?(\d+)["']?/i)
    const level = Math.min(6, Math.max(1, Number(levelMatch?.[1] || 3)))
    return `\n${'#'.repeat(level)} ${edXmlToMarkdown(inner)}\n\n`
  })

  text = text.replace(/<blockquote\b[^>]*>([\s\S]*?)<\/blockquote>/gi, (_m, inner: string) => {
    const lines = edXmlToMarkdown(inner).split('\n').map(line => `> ${line}`).join('\n')
    return `\n${lines}\n\n`
  })

  text = text.replace(/<link\b([^>]*)>([\s\S]*?)<\/link>/gi, (_m, attrs: string, inner: string) => {
    const hrefMatch = attrs.match(/href\s*=\s*["']([^"']*)["']/i)
    const label = edXmlToMarkdown(inner) || hrefMatch?.[1] || ''
    return hrefMatch?.[1] ? `[${label}](${decodeXmlEntities(hrefMatch[1])})` : label
  })

  text = text.replace(/<image\b([^>]*)\/?>/gi, (_m, attrs: string) => {
    const srcMatch = attrs.match(/src\s*=\s*["']([^"']*)["']/i)
    const altMatch = attrs.match(/alt\s*=\s*["']([^"']*)["']/i)
    const alt = altMatch?.[1] ? decodeXmlEntities(altMatch[1]) : 'image'
    return srcMatch?.[1] ? `![${alt}](${decodeXmlEntities(srcMatch[1])})` : ''
  })

  text = text.replace(/<math\b[^>]*>([\s\S]*?)<\/math>/gi, (_m, inner: string) => {
    const expr = decodeXmlEntities(inner).trim()
    return expr.includes('\n') ? `\n$$\n${expr}\n$$\n` : `$${expr}$`
  })

  text = text.replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, (_m, inner: string) => `\`${decodeXmlEntities(inner)}\``)
  text = text.replace(/<(?:bold|strong)\b[^>]*>([\s\S]*?)<\/(?:bold|strong)>/gi, (_m, inner: string) => `**${inner}**`)
  text = text.replace(/<(?:italic|em)\b[^>]*>([\s\S]*?)<\/(?:italic|em)>/gi, (_m, inner: string) => `*${inner}*`)
  text = text.replace(/<strikethrough\b[^>]*>([\s\S]*?)<\/strikethrough>/gi, (_m, inner: string) => `~~${inner}~~`)
  text = text.replace(/<(?:break|br)\b[^>]*\/?>/gi, '\n')
  text = text.replace(/<paragraph\b[^>]*>([\s\S]*?)<\/paragraph>/gi, (_m, inner: string) => `${inner.trim()}\n\n`)
  text = text.replace(/<[^>]+>/g, '')
  text = decodeXmlEntities(text)
  text = text.replace(/\n{3,}/g, '\n\n').trim()

  return text || (fallbackDocument || '').trim()
}

function collectEndorsedAnswers(comments: EdComment[] = []): EdComment[] {
  const endorsed: EdComment[] = []
  for (const comment of comments) {
    if (comment.is_endorsed) {
      endorsed.push(comment)
    } else if (comment.comments?.length) {
      endorsed.push(...collectEndorsedAnswers(comment.comments))
    }
  }
  return endorsed
}

/**
 * Include threads that are marked answered/resolved.
 */
export function isAnsweredThread(thread: EdThread): boolean {
  return Boolean(thread.is_answered)
}

/** @deprecated Use isAnsweredThread */
export const isResolvedAndEndorsedThread = isAnsweredThread

function escapeChunkAttr(value: string): string {
  return value.replace(/"/g, "'").replace(/[\r\n]+/g, ' ').trim()
}

function roleLabel(role?: string): string {
  if (!role) return ''
  const normalized = role.toLowerCase()
  if (normalized === 'admin' || normalized === 'instructor') return 'Instructor'
  if (normalized === 'staff' || normalized === 'ta' || normalized === 'tutor') return 'Staff / TA'
  return 'Student'
}

function formatCommentTree(comments: EdComment[] = [], depth = 0): string {
  const parts: string[] = []
  for (const comment of comments) {
    const body = edXmlToMarkdown(comment.content, comment.document)
    if (!body) continue
    const author = roleLabel(comment.user?.course_role)
    const badge = comment.is_endorsed ? 'Endorsed' : ''
    const meta = [author, badge].filter(Boolean).join(' · ')
    const prefix = depth > 0 ? `${'  '.repeat(depth)}- ` : ''
    const formatted = meta ? `${prefix}**${meta}:**\n${body}` : `${prefix}${body}`
    parts.push(formatted)
    if (comment.comments?.length) {
      const nested = formatCommentTree(comment.comments, depth + 1)
      if (nested) parts.push(nested)
    }
  }
  return parts.join('\n\n')
}

export function threadCategoryLabel(thread: EdThread): string {
  const parts = [thread.category, thread.subcategory, thread.subsubcategory].map(p => (p || '').trim()).filter(Boolean)
  return parts.length ? parts.join(' / ') : 'General'
}

export function sanitizeCategoryFilename(category: string): string {
  const base = category
    .split('/')[0]
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
  return base || 'General'
}

/**
 * Format an answered Ed thread as a self-contained TokenSmith Markdown chunk.
 */
export function formatEdThreadMarkdown(thread: EdThread, courseId: string, region: EdRegion): string {
  const title = (thread.title || `Thread #${thread.number}`).trim()
  const category = threadCategoryLabel(thread)
  const url = edThreadWebUrl(region, courseId, thread.id)
  const question = edXmlToMarkdown(thread.content, thread.document)

  const rawAnswers = [
    ...(thread.answers ?? []),
    ...collectEndorsedAnswers(thread.comments)
  ]
  const uniqueAnswers = rawAnswers
    .filter((item, idx, arr) => arr.findIndex(other => other.id === item.id) === idx)
    .sort((a, b) => Number(Boolean(b.is_endorsed)) - Number(Boolean(a.is_endorsed)))

  const hasEndorsed = uniqueAnswers.some(answer => answer.is_endorsed) || (thread.endorsed_answer_count ?? 0) > 0
  const statusLabel = hasEndorsed ? 'Resolved · Endorsed' : 'Resolved · Answered'

  const lines: string[] = [
    `<!-- tokensmith:chunk id="ed-${thread.id}" section="${escapeChunkAttr(`#${thread.number}: ${title}`)}" kind="qa" -->`,
    `## #${thread.number}: ${title}`,
    `- **Category:** ${category}`,
    `- **Status:** ${statusLabel}`,
    `- **Link:** ${url}`,
    '',
    '### Question',
    question || '(No question body)',
    '',
    '### Answers'
  ]

  if (uniqueAnswers.length) {
    lines.push(formatCommentTree(uniqueAnswers))
  } else if (thread.comments?.length) {
    lines.push(formatCommentTree(thread.comments))
  } else {
    lines.push('(Answer unavailable)')
  }

  return lines.join('\n').trim()
}

/**
 * Group formatted thread markdown blocks into category .md files.
 * Caps file count well below TokenSmith's MAX_FOLDER_FILES (120).
 */
export function buildEdMarkdownFiles(
  threads: Array<{ category: string; number: number; markdown: string }>,
  courseTitle: string
): Map<string, string> {
  const byFile = new Map<string, Array<{ number: number; markdown: string }>>()
  for (const thread of threads) {
    const stem = sanitizeCategoryFilename(thread.category)
    const bucket = byFile.get(stem) ?? []
    bucket.push({ number: thread.number, markdown: thread.markdown })
    byFile.set(stem, bucket)
  }

  // Keep under MAX_FOLDER_FILES (120) if a course has unusually many top-level categories
  const entries = [...byFile.entries()]
  if (entries.length > 100) {
    const kept = new Map(entries.slice(0, 99))
    const overflow: Array<{ number: number; markdown: string }> = []
    for (const [, items] of entries.slice(99)) {
      overflow.push(...items)
    }
    kept.set('Other', overflow)
    byFile.clear()
    for (const [k, v] of kept) byFile.set(k, v)
  }

  const files = new Map<string, string>()
  for (const [stem, items] of byFile.entries()) {
    const sorted = [...items].sort((a, b) => a.number - b.number)
    const header = `# ${courseTitle} — ${stem}\n\n`
    files.set(`EdStem - ${stem}.md`, `${header}${sorted.map(item => item.markdown).join('\n\n---\n\n')}\n`)
  }
  return files
}
