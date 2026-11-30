import { afterEach, vi } from 'vitest'
import { cleanup } from '@testing-library/react'

afterEach(() => { cleanup(); sessionStorage.clear(); localStorage.clear(); delete window.tokensmith })
Object.defineProperty(HTMLDialogElement.prototype, 'showModal', { value() { this.setAttribute('open', '') } })
Object.defineProperty(HTMLDialogElement.prototype, 'close', { value() { this.removeAttribute('open') } })
Element.prototype.scrollIntoView = vi.fn()
Element.prototype.scrollTo = vi.fn()
window.matchMedia = vi.fn().mockImplementation(query => ({ matches: false, media: query, addEventListener() {}, removeEventListener() {} }))
globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} }
