// providerContext.ts

import {
  ProviderAPIConfig,
  ProviderConfigs,
  RequestHandlers,
} from '../../providers/types';
import Providers from '../../providers';
import { RequestContext } from './requestContext';
import { ANTHROPIC, AZURE_OPEN_AI } from '../../globals';
import { GatewayError } from '../../errors/GatewayError';
import { isValidCustomHost } from '../../middlewares/requestValidator';

// The only upstreams Pollinations gen calls through this gateway. Any other
// host, however a header or config builds it, would make the gateway an open
// relay. Add a host here when gen routes a new provider through the gateway.
const ALLOWED_UPSTREAM_HOSTS = [
  /^api\.openai\.com$/,
  /^api\.anthropic\.com$/,
  /^generativelanguage\.googleapis\.com$/,
  /^([a-z0-9-]+-)?aiplatform\.googleapis\.com$/,
  /^[a-z0-9-]+\.openai\.azure\.com$/,
  /^bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com$/,
  /^api\.fireworks\.ai$/,
  /^api\.deepinfra\.com$/,
  /^api\.inferenceport\.ai$/,
  /^api\.mistral\.ai$/,
  /^ai-gateway\.vercel\.sh$/,
  /^api\.perplexity\.ai$/,
  /^oai\.endpoints\.kepler\.ai\.cloud\.ovh\.net$/,
];

export class ProviderContext {
  constructor(private provider: string) {
    if (!Providers[provider]) {
      throw new GatewayError(`Provider ${provider} not found`);
    }
  }

  get providerConfig(): ProviderConfigs {
    return Providers[this.provider];
  }

  get apiConfig(): ProviderAPIConfig {
    return this.providerConfig.api;
  }

  async getHeaders(context: RequestContext): Promise<Record<string, any>> {
    return await this.apiConfig?.headers({
      c: context.honoContext,
      providerOptions: context.providerOption,
      fn: context.endpoint,
      transformedRequestBody: context.transformedRequestBody,
      transformedRequestUrl: context.requestURL,
      gatewayRequestBody: context.params,
    });
  }

  /**
   * Get the base URL for the provider. Be careful, this returns a promise.
   * @returns The base URL for the provider.
   */
  async getBaseURL(context: RequestContext): Promise<string> {
    return await this.apiConfig.getBaseURL({
      providerOptions: context.providerOption,
      fn: context.endpoint,
      c: context.honoContext,
      gatewayRequestURL: context.honoContext.req.url,
      params: context.params,
    });
  }

  getEndpointPath(context: RequestContext): string {
    return this.apiConfig.getEndpoint({
      c: context.honoContext,
      providerOptions: context.providerOption,
      fn: context.endpoint,
      gatewayRequestBodyJSON: context.params,
      gatewayRequestBody: {}, // not using anywhere.
      gatewayRequestURL: context.honoContext.req.url,
    });
  }

  getProxyPath(context: RequestContext, baseURL: string): string {
    let reqURL = new URL(context.honoContext.req.url);
    let reqPath = reqURL.pathname;
    const reqQuery = reqURL.search;
    const proxyEndpointPath =
      reqURL.pathname.indexOf('/v1/proxy') > -1 ? '/v1/proxy' : '/v1';
    reqPath = reqPath.replace(proxyEndpointPath, '');

    if (
      this.provider === AZURE_OPEN_AI &&
      reqPath.includes('.openai.azure.com')
    ) {
      return `https:/${reqPath}${reqQuery}`;
    }

    if (this.apiConfig?.getProxyEndpoint) {
      return `${baseURL}${this.apiConfig.getProxyEndpoint({
        reqPath,
        reqQuery,
        providerOptions: context.providerOption,
      })}`;
    }

    let proxyPath = `${baseURL}${reqPath}${reqQuery}`;

    if (this.provider === ANTHROPIC) {
      proxyPath = proxyPath.replace('/v1/v1/', '/v1/');
    }

    return proxyPath;
  }

  async getFullURL(context: RequestContext): Promise<string> {
    // Config customHost does not pass through the header check.
    const { customHost } = context;
    if (customHost && !isValidCustomHost(customHost, context.honoContext)) {
      throw new GatewayError('Invalid custom host', 400);
    }
    // Bedrock builds hosts from the region and may fetch before returning.
    const { awsRegion } = context.providerOption;
    if (awsRegion && !/^[a-z0-9-]+$/.test(awsRegion)) {
      throw new GatewayError('Invalid AWS region', 400);
    }
    const baseURL = customHost || (await this.getBaseURL(context));
    let url: string;
    if (context.endpoint === 'proxy') {
      url = this.getProxyPath(context, baseURL);
    } else {
      const endpointPath = this.getEndpointPath(context);
      url = `${baseURL}${endpointPath}`;
    }

    const { hostname, username, password, protocol } = new URL(url);
    if (
      protocol !== 'https:' ||
      username ||
      password ||
      !ALLOWED_UPSTREAM_HOSTS.some((host) => host.test(hostname))
    ) {
      throw new GatewayError('Upstream host not allowed', 400);
    }
    return url;
  }

  get requestHandlers(): RequestHandlers {
    return this.providerConfig?.requestHandlers ?? {};
  }

  hasRequestHandler(context: RequestContext): boolean {
    return Boolean(this.requestHandlers?.[context.endpoint]);
  }

  getRequestHandler(
    context: RequestContext
  ): (() => Promise<Response>) | undefined {
    const requestHandler = this.requestHandlers?.[context.endpoint];
    if (!requestHandler) {
      return undefined;
    }

    return () =>
      requestHandler({
        c: context.honoContext,
        providerOptions: context.providerOption,
        requestURL: context.honoContext.req.url,
        requestHeaders: context.requestHeaders,
        requestBody: context.requestBody,
      });
  }
}
