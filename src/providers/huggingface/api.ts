import { ProviderAPIConfig } from '../types';

const HuggingfaceAPIConfig: ProviderAPIConfig = {
  getBaseURL: () => 'https://api-inference.huggingface.co',
  headers: ({ providerOptions }) => ({
    Authorization: `Bearer ${providerOptions.apiKey}`,
  }),
  getEndpoint: ({ fn, gatewayRequestBodyJSON }) => {
    const { model } = gatewayRequestBodyJSON;
    switch (fn) {
      case 'chatComplete':
        return `/models/${model}/v1/chat/completions`;
      case 'complete':
        return `/models/${model}/v1/completions`;
      default:
        return '';
    }
  },
};

export default HuggingfaceAPIConfig;
