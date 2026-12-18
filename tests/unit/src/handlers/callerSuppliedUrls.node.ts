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

it('sends chat completions only to the providers gen uses', async () => {
  for (const headers of [
    // An external custom host, in a header or a config
    {
      'x-portkey-provider': 'openai',
      'x-portkey-custom-host': 'https://example.com/v1',
    },
    config({ provider: 'openai', custom_host: 'https://example.com/v1' }),
    // A host smuggled through an Azure resource name or an AWS region
    {
      'x-portkey-provider': 'azure-openai',
      'x-portkey-azure-resource-name': 'example.com/x#',
      'x-portkey-azure-deployment-id': 'd',
      'x-portkey-azure-api-version': 'v',
    },
    {
      'x-portkey-provider': 'bedrock',
      'x-portkey-aws-region': 'x@example.com/',
      'x-portkey-aws-access-key-id': 'a',
      'x-portkey-aws-secret-access-key': 's',
    },
    // Providers gen does not route through the gateway
    { 'x-portkey-provider': 'huggingface' },
    {
      'x-portkey-provider': 'ollama',
      'x-portkey-custom-host': 'https://example.com',
    },
  ]) {
    assert.deepEqual(await send(headers), refused, JSON.stringify(headers));
  }
  const allowed: string[] = [];
  for (const headers of [
    {
      'x-portkey-provider': 'openai',
      'x-portkey-custom-host': 'https://api.mistral.ai/v1',
    },
    {
      'x-portkey-provider': 'azure-openai',
      'x-portkey-azure-resource-name': 'myceli',
      'x-portkey-azure-deployment-id': 'd',
      'x-portkey-azure-api-version': 'v',
    },
    {
      'x-portkey-provider': 'bedrock',
      'x-portkey-aws-region': 'us-east-1',
      'x-portkey-aws-access-key-id': 'a',
      'x-portkey-aws-secret-access-key': 's',
    },
  ]) {
    allowed.push(new URL((await send(headers)).fetched[0]).host);
  }
  assert.deepEqual(allowed, [
    'api.mistral.ai',
    'myceli.openai.azure.com',
    'bedrock-runtime.us-east-1.amazonaws.com',
  ]);
});

it('serves only chat completions', async () => {
  assert.deepEqual(
    await send({ 'x-portkey-provider': 'openai' }, 'proxy/chat'),
    {
      status: 404,
      fetched: [],
    }
  );
  const embeddings = await app.request('/v1/embeddings', { method: 'POST' });
  assert.equal(embeddings.status, 404);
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

it('refuses our own zones as custom hosts', async () => {
  const ownZone = 'https://gen.pollinations.ai';
  assert.deepEqual(
    await send({
      'x-portkey-provider': 'openai',
      'x-portkey-custom-host': ownZone,
    }),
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
});
