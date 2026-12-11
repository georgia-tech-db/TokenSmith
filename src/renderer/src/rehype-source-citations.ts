import type { Element, ElementContent, Root } from 'hast'
import type { Plugin } from 'unified'

export function sourceCitationHref(id: number): string {
  return `#tokensmith-source-${id}`
}

// Process prose after Markdown and math are parsed so literal markers in code
// and formulas remain untouched.
export const rehypeSourceCitations: Plugin<[ReadonlySet<string> | undefined], Root> = (hrefs) => (tree) => {
  if (!hrefs) return
  const allowedHrefs = hrefs

  function visit(parent: Element | Root) {
    const children = parent.children
    for (let index = 0; index < children.length; index++) {
      const node = children[index]
      if (node.type === 'element' && !['a', 'code', 'pre'].includes(node.tagName)) visit(node)
      if (node.type !== 'text') continue

      const replacement: ElementContent[] = []
      let offset = 0
      for (const match of node.value.matchAll(/\[\s*S[1-9]\d*(?:\s*[,;]\s*S?[1-9]\d*)*\s*\]/gi)) {
        const start = match.index
        if (start > offset) replacement.push({ type: 'text', value: node.value.slice(offset, start) })
        const ids = new Set(match[0].match(/[1-9]\d*/g))
        for (const id of ids) {
          const href = sourceCitationHref(Number(id))
          if (!allowedHrefs.has(href)) continue
          replacement.push({
            type: 'element', tagName: 'a', properties: { href },
            children: [{ type: 'text', value: `[${id}]` }]
          })
        }
        offset = start + match[0].length
      }
      if (!offset) continue
      if (offset < node.value.length) replacement.push({ type: 'text', value: node.value.slice(offset) })
      children.splice(index, 1, ...replacement)
      index += replacement.length - 1
    }
  }

  visit(tree)
}
