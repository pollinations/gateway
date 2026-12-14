import assert from 'node:assert/strict';
import { it } from 'node:test';
import { GatewayError } from '../../../../src/errors/GatewayError';
import { constructConfigFromRequestHeaders } from '../../../../src/handlers/handlerUtils';
import { HooksManager } from '../../../../src/middlewares/hooks';
import { HookObject, HookType } from '../../../../src/middlewares/hooks/types';
import HuggingfaceAPIConfig from '../../../../src/providers/huggingface/api';

it('ignores Hugging Face base URL overrides', () => {
  const fromHeader = constructConfigFromRequestHeaders({
    'x-portkey-provider': 'huggingface',
    'x-portkey-huggingface-base-url': 'https://example.com',
  });
  const fromConfig = constructConfigFromRequestHeaders({
    'x-portkey-config': JSON.stringify({
      provider: 'huggingface',
      huggingface_base_url: 'https://example.com',
    }),
  });
  for (const providerOptions of [fromHeader, fromConfig]) {
    const args = {
      providerOptions,
      fn: 'chatComplete',
      gatewayRequestBodyJSON: { model: 'm' },
    } as any;
    assert.equal(
      `${HuggingfaceAPIConfig.getBaseURL(args)}${HuggingfaceAPIConfig.getEndpoint(args)}`,
      'https://api-inference.huggingface.co/models/m/v1/chat/completions'
    );
  }
});

it('refuses caller-supplied hooks before any plugin runs', () => {
  const hook: HookObject = {
    type: HookType.GUARDRAIL,
    id: 'h',
    eventType: 'beforeRequestHook',
    checks: [{ id: 'default.log', parameters: {} }],
  };
  const span = (before: HookObject[], after: HookObject[]) =>
    new HooksManager().createSpan(
      {},
      {},
      'openai',
      false,
      before,
      after,
      null,
      'chatComplete',
      {}
    );
  for (const [before, after] of [
    [[hook], []],
    [[], [{ ...hook, eventType: 'afterRequestHook' as const }]],
  ]) {
    assert.throws(
      () => span(before, after),
      (error) => error instanceof GatewayError && error.status === 400
    );
  }
  assert.ok(span([], []).id);
});
