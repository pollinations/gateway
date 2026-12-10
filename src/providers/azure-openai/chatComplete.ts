import { AZURE_OPEN_AI, CONTENT_TYPES } from '../../globals';
import { OpenAIErrorResponseTransform } from '../openai/utils';
import { generateErrorResponse } from '../utils';
import {
  ChatCompletionResponse,
  ErrorResponse,
  ProviderConfig,
} from '../types';
import {
  hasFunctionTools,
  isAzureResponsesChatCompatibilityEnabled,
} from './chatCompletionsResponses';
import { getAzureModelValue } from './utils';

// TODOS: this configuration does not enforce the maximum token limit for the input parameter. If you want to enforce this, you might need to add a custom validation function or a max property to the ParameterConfig interface, and then use it in the input configuration. However, this might be complex because the token count is not a simple length check, but depends on the specific tokenization method used by the model.

export const AzureOpenAIChatCompleteConfig: ProviderConfig = {
  model: {
    param: 'model',
    transform: getAzureModelValue,
  },
  messages: {
    param: 'messages',
    default: '',
  },
  functions: {
    param: 'functions',
  },
  function_call: {
    param: 'function_call',
  },
  max_tokens: {
    param: 'max_tokens',
    default: 100,
    min: 0,
  },
  max_completion_tokens: {
    param: 'max_completion_tokens',
    default: 100,
    min: 0,
  },
  temperature: {
    param: 'temperature',
    default: 1,
    min: 0,
    max: 2,
  },
  top_p: {
    param: 'top_p',
    default: 1,
    min: 0,
    max: 1,
  },
  n: {
    param: 'n',
    default: 1,
  },
  stream: {
    param: 'stream',
    default: false,
  },
  stop: {
    param: 'stop',
  },
  presence_penalty: {
    param: 'presence_penalty',
    min: -2,
    max: 2,
  },
  frequency_penalty: {
    param: 'frequency_penalty',
    min: -2,
    max: 2,
  },
  logit_bias: {
    param: 'logit_bias',
  },
  user: {
    param: 'user',
  },
  tools: {
    param: 'tools',
  },
  tool_choice: {
    param: 'tool_choice',
  },
  parallel_tool_calls: {
    param: 'parallel_tool_calls',
  },
  response_format: {
    param: 'response_format',
  },
  store: {
    param: 'store',
  },
  metadata: {
    param: 'metadata',
  },
  modalities: {
    param: 'modalities',
  },
  audio: {
    param: 'audio',
  },
  seed: {
    param: 'seed',
  },
  prediction: {
    param: 'prediction',
  },
  reasoning_effort: {
    param: 'reasoning_effort',
    transform: (params, providerOptions) =>
      params.reasoning_effort === 'none' &&
      isAzureResponsesChatCompatibilityEnabled(providerOptions) &&
      hasFunctionTools(params)
        ? undefined
        : params.reasoning_effort,
  },
  stream_options: {
    param: 'stream_options',
  },
  logprobs: {
    param: 'logprobs',
    default: false,
  },
  top_logprobs: {
    param: 'top_logprobs',
  },
  web_search_options: {
    param: 'web_search_options',
  },
  prompt_cache_key: {
    param: 'prompt_cache_key',
  },
  safety_identifier: {
    param: 'safety_identifier',
  },
  verbosity: {
    param: 'verbosity',
  },
};

interface AzureOpenAIChatCompleteResponse extends ChatCompletionResponse {}

export const AzureOpenAIResponseTransform: (
  response: AzureOpenAIChatCompleteResponse | ErrorResponse,
  responseStatus: number
) => ChatCompletionResponse | ErrorResponse = (response, responseStatus) => {
  if (responseStatus !== 200 && 'error' in response) {
    return OpenAIErrorResponseTransform(response, AZURE_OPEN_AI);
  }

  return response;
};

// Azure can send HTTP 400 with a terminal chat chunk instead of a JSON error.
export async function azureChatStreamErrorResponse(upstream: Response) {
  const body = await upstream.text();
  for (const event of body.split(/\r?\n\r?\n/)) {
    const data = event
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n');
    if (!data || data === '[DONE]') continue;
    let chunk;
    try {
      chunk = JSON.parse(data);
    } catch {
      continue;
    }
    const filtered =
      Array.isArray(chunk?.choices) &&
      chunk.choices.find(
        (choice: { finish_reason?: string }) =>
          choice?.finish_reason === 'content_filter'
      );
    if (!chunk?.error && !filtered) continue;

    const responseJson = generateErrorResponse(
      chunk.error ??
        filtered.content_filter_results?.error ?? {
          code: 'content_filter',
          message: 'Response blocked by the Azure content filter.',
        },
      AZURE_OPEN_AI
    );
    const headers = new Headers(upstream.headers);
    headers.set('content-type', CONTENT_TYPES.APPLICATION_JSON);
    headers.delete('content-length');
    return {
      response: new Response(JSON.stringify(responseJson), {
        status: upstream.status,
        statusText: upstream.statusText,
        headers,
      }),
      responseJson,
      originalResponseJson: chunk,
    };
  }
  return { response: new Response(body, upstream), responseJson: null };
}
