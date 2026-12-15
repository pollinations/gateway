import assert from 'node:assert/strict';
import { it } from 'node:test';
import { Hono } from 'hono';
import app from '../../../../src/index';
import { realTimeHandler } from '../../../../src/handlers/realtimeHandler';

const fetched: string[] = [];
globalThis.fetch = async (input) => {
  fetched.push(String(input instanceof Request ? input.url : input));
  return Response.json({});
};

const send = async (headers: Record<string, string>, path = 'chat') => {
  fetched.length = 0;
  const response = await app.request(`/v1/${path}/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', ...headers },
    body: JSON.stringify({
      model: 'm',
      messages: [{ role: 'user', content: 'hi' }],
    }),
  });
  return { status: response.status, fetched: [...fetched] };
};
const config = (value: object) => ({
  'x-portkey-config': JSON.stringify({ api_key: 'k', ...value }),
});
const hook = {
  type: 'guardrail',
  id: 'h',
  checks: [
    { id: 'default.log', parameters: { logURL: 'https://example.com' } },
  ],
};
const refused = { status: 400, fetched: [] };

it('sends Hugging Face requests only to Hugging Face', async () => {
  for (const headers of [
    {
      'x-portkey-provider': 'huggingface',
      'x-portkey-huggingface-base-url': 'https://example.com',
    },
    config({
      provider: 'huggingface',
      huggingface_base_url: 'https://example.com',
    }),
  ]) {
    const { fetched } = await send(headers);
    assert.deepEqual(fetched, [
      'https://api-inference.huggingface.co/models/m/v1/chat/completions',
    ]);
  }
});

it('refuses hooks and guardrails before any plugin runs', async () => {
  assert.deepEqual(
    await send(config({ provider: 'openai', before_request_hooks: [hook] })),
    refused
  );
  assert.deepEqual(
    await send({
      'x-portkey-provider': 'openai',
      'x-portkey-default-input-guardrails': JSON.stringify([hook]),
    }),
    refused
  );
});

it('refuses our own zones as custom hosts on every route', async () => {
  const ownZone = 'https://gen.pollinations.ai';
  assert.deepEqual(
    await send(
      { 'x-portkey-provider': 'openai', 'x-portkey-custom-host': ownZone },
      'proxy/chat'
    ),
    refused
  );
  assert.deepEqual(
    await send(config({ provider: 'openai', customHost: ownZone })),
    refused
  );
  // Realtime is registered only on Workers, so mount its handler directly.
  const realtime = await new Hono()
    .get('/v1/realtime', realTimeHandler)
    .request('/v1/realtime', {
      headers: config({ provider: 'ollama', custom_host: ownZone }),
    });
  assert.equal(realtime.status, 400);
  assert.deepEqual(
    await send({
      'x-portkey-provider': 'openai',
      'x-portkey-custom-host': 'http://localhost:6379',
    }),
    refused
  );
  const { fetched } = await send({
    'x-portkey-provider': 'openai',
    'x-portkey-custom-host': 'https://openrouter.ai/api/v1',
  });
  assert.deepEqual(fetched, ['https://openrouter.ai/api/v1/chat/completions']);
});
