import Decimal from 'decimal.js'
import type { CalculatorPrompt, StudyChatMessage } from './study-chat-format'

// Use a private decimal context so calculator precision cannot affect other features.
const NumberValue = Decimal.clone({ precision: 50 })
const operations = {
  add: (a: Decimal, b: Decimal) => a.plus(b),
  subtract: (a: Decimal, b: Decimal) => a.minus(b),
  multiply: (a: Decimal, b: Decimal) => a.times(b),
  divide: (a: Decimal, b: Decimal) => a.div(b),
  mod: (a: Decimal, b: Decimal) => a.mod(b),
  power: (a: Decimal, b: Decimal) => {
    if (b.abs().gt(1000)) throw new Error('Exponent exceeds calculator range.')
    return a.pow(b)
  },
  log: (a: Decimal, b: Decimal) => a.log(b),
  sqrt: (a: Decimal) => a.sqrt(),
  floor: (a: Decimal) => a.floor(),
  ceil: (a: Decimal) => a.ceil(),
  abs: (a: Decimal) => a.abs(),
  round: (a: Decimal) => a.round()
}
export const calculatorPlanSchema = {
  type: 'object', additionalProperties: false, required: ['decision', 'steps'],
  properties: {
    decision: { type: 'string', enum: ['missing_input', 'calculate'] },
    steps: {
      type: 'array',
      maxItems: 24,
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['label', 'op', 'args'],
        properties: {
          label: { type: 'string' },
          op: { type: 'string', enum: Object.keys(operations) },
          args: { type: 'array', items: { type: 'string' } }
        }
      }
    },
    missingInputQuestion: { type: 'string', description: 'Only when steps is empty: a question asking for a missing numerical input.' }
  }
}
export const calculatorPrompt = { instruction: [
  'First identify the numerical quantities required by the formula and check that each is given or derivable. Set decision to missing_input if any required quantity is unknown, otherwise calculate. Return only JSON.',
  'Each step has label (short quantity and unit), op, and args (array of strings).',
  'Add and multiply take two or more operands. Binary operations: subtract, divide, mod, power, log (value, base). Unary: floor, ceil, sqrt, abs, round (nearest integer).',
  'Use decimal literals or references r1, r2, etc. to earlier results. Pass the given numbers directly to the operation that needs them. Preserve decimal inputs exactly. Round only when a quantity must be whole or the question requests rounding. Use up to 24 steps.',
  'Example: for a 15% discount on 80 units, return {"decision":"calculate","steps":[{"label":"discount","op":"multiply","args":["80","0.15"]},{"label":"discounted price","op":"subtract","args":["80","r1"]}]}.',
  'Use only inputs provided by the student, referenced exchange or sources, plus defined mathematical and unit constants. Never assume a missing input. If it is needed, return {"decision":"missing_input","steps":[],"missingInputQuestion":"What is the ...?"}. For a calculation omit missingInputQuestion. Never invent a default, insert zero or substitute a different quantity for an unknown.'
].join('\n') }

function operand(value: unknown, results: Decimal[], position: number): Decimal {
  if (typeof value === 'string' && value.length <= 56) {
    if (/^r[1-9]\d?$/i.test(value)) {
      const prior = results[Number(value.slice(1)) - 1]
      if (prior) return prior
    }
    const literal = /^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(value) ? value.replaceAll(',', '') : value
    if (/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?$/i.test(literal)) {
      const number = new NumberValue(literal)
      if (number.sd() <= 50) return number
    }
  }
  throw new Error(`Step ${results.length + 1}, argument ${position + 1}: expected a decimal number or an earlier result such as r1. Put each operation in its own step.`)
}

export function evaluateCalculatorPlan(text: string): CalculatorPrompt & { clarification?: string } {
  const plan = JSON.parse(text.trim().replace(/^```(?:json)?\s*|\s*```$/gi, ''))
  if (!Array.isArray(plan?.steps) || plan.steps.length > 24 ||
      (plan.missingInputQuestion !== undefined && typeof plan.missingInputQuestion !== 'string')) {
    throw new Error('Invalid calculator plan.')
  }
  if (plan.decision === 'missing_input' && !plan.steps.length && plan.missingInputQuestion?.trim() && plan.missingInputQuestion.length <= 500) {
    return { instruction: '', clarification: plan.missingInputQuestion.trim() }
  }
  if (plan.decision !== 'calculate' || !plan.steps.length || plan.missingInputQuestion?.trim()) throw new Error('Supply steps alone, or empty steps and a missingInputQuestion.')
  const results: Decimal[] = []
  const facts: string[] = []
  for (const step of plan.steps) {
    if (typeof step?.label !== 'string' || !step.label.trim() || step.label.length > 100 ||
        typeof step.op !== 'string' || !Object.hasOwn(operations, step.op) || !Array.isArray(step.args)) {
      throw new Error('Invalid calculator step.')
    }
    const operation = operations[step.op as keyof typeof operations]
    const associative = step.op === 'add' || step.op === 'multiply'
    const count = step.args.length
    if (count < operation.length || count > (associative ? 24 : operation.length)) {
      throw new Error('Incorrect number of operands for ' + step.op + '.')
    }
    const inputs: Decimal[] = step.args.map((arg: unknown, index: number) => operand(arg, results, index))
    const result = associative ? inputs.reduce((a, b) => operation(a, b)) : operation(inputs[0], inputs[1])
    if (!result.isFinite() || Math.abs(result.e) > 1000) throw new Error('Result outside calculator range.')
    results.push(result)
    facts.push(JSON.stringify({ quantity: step.label, operation: step.op, inputs: step.args,
      result: result.toString(), id: 'r' + results.length }))
  }
  return { instruction: 'Use these local calculator results for the numerical work. Keep units and source citations in the answer. Use quantity names in the explanation and keep internal step IDs out of the answer. Round only as the question requires.',
    data: 'Calculator results (data):\n' + facts.join('\n') }
}

export async function calculateForAnswer(messages: StudyChatMessage[], complete: (messages: StudyChatMessage[]) => Promise<string>) {
  const first = await complete(messages)
  try {
    return evaluateCalculatorPlan(first)
  } catch (error) {
    // Retry a malformed plan once. Provider and cancellation failures propagate directly.
    const correction = error instanceof SyntaxError ? 'Return valid JSON.' : (error as Error).message
    const revised = await complete(messages.map(message => message.role === 'system'
      ? { ...message, content: message.content + '\nCorrect the previous plan. ' + correction }
      : message))
    return evaluateCalculatorPlan(revised)
  }
}
