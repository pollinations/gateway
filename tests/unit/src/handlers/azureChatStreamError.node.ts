import assert from 'node:assert/strict';
import { it } from 'node:test';
import { Hono } from 'hono';
import { AZURE_OPEN_AI } from '../../../../src/globals';
import { responseHandler } from '../../../../src/handlers/responseHandlers';

it('returns Azure’s streamed content-filter rejection as HTTP 400', async () => {
  const error = {
    code: 'content_filter',
    message: "Response content blocked by label 'MultiSeverity_SexualScore'.",
  };
  const choice = {
    delta: {},
    finish_reason: 'content_filter',
    index: 0,
    content_filter_results: { error },
  };
  const upstream = new Response(
    `data: ${JSON.stringify({ choices: [choice] })}\n\n`,
    {
      status: 400,
      headers: { 'content-type': 'text/event-stream; charset=utf-8' },
    }
  );
  const route = '/v1/chat/completions';
  const app = new Hono();
  app.post(route, async (c) => {
    const { response } = await responseHandler(
      c,
      upstream,
      true,
      { provider: AZURE_OPEN_AI },
      'chatComplete',
      route,
      false,
      {},
      false,
      route,
      false,
      'test'
    );
    return response;
  });
  const result = await app.request(route, { method: 'POST' });
  assert.equal(result.status, 400);
  assert.equal(result.headers.get('content-type'), 'application/json');
  assert.deepEqual(await result.json(), {
    provider: AZURE_OPEN_AI,
    error: {
      ...error,
      message: `${AZURE_OPEN_AI} error: ${error.message}`,
      type: null,
      param: null,
    },
  });
});
