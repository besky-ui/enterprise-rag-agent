export type TaskStatus = 'pending' | 'in_progress' | 'done';
export type Task = { id: number; title: string; status: TaskStatus; priority: 'low'|'normal'|'high'; version: number; created_at: string; updated_at: string };
export type TaskPage = { tasks: Task[]; has_more: boolean; next_after_id: number|null };
export type QueryResult = { route: string; status: string; answer: string|null; node_path: string[]; specialist_path: string[]; approval_thread: string|null; sources: {id: number|string; title: string}[]; tool_calls: string[]; latency_ms: number };
export type Approval = { thread: string; operation_id: string; proposal: Record<string, unknown>|null; status: string; result: Record<string, unknown>|null; pending: boolean };
export type Phase = { count: number; total_ms: number; mean_ms: number; errors: number };
export type Metrics = { scope: string; requests: number; mean_request_ms: number; http_status: Record<string,number>; endpoints: Record<string,number>; agent_status: Record<string,number>; tools: Record<string,number>; phases: Record<string,Phase> };
export class ApiError extends Error {
  status: number;
  retryAfter: string|null;
  constructor(status: number, message: string, retryAfter: string|null = null) {
    super(message); this.name = 'ApiError'; this.status = status; this.retryAfter = retryAfter;
  }
}
export function isThread(value: string): boolean { return /^api-[a-f0-9]{32}$/.test(value); }
export function isOperation(value: string): boolean { return /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(value); }
export function makeApi(key: string, transport: typeof fetch = fetch) {
  async function request<T>(path: string, body?: object): Promise<T> {
    const headers: Record<string,string> = {Accept:'application/json'};
    if (path.startsWith('/v1/')) headers['X-API-Key'] = key;
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    let response: Response;
    try { response = await transport(path,{method:body === undefined?'GET':'POST',headers,body:body === undefined?undefined:JSON.stringify(body),cache:'no-store',credentials:'omit',redirect:'error'}); }
    catch { throw new Error('Cannot reach the local API. Check the Docker services or local development proxy.'); }
    if (!response.ok) {
      const hints: Record<number,string> = {401:'Missing or invalid API key.',404:'Resource not found.',409:'Proposal is no longer pending or does not match. Refresh before continuing.',422:'Invalid request.',429:'Rate limit reached.',502:'Agent operation failed. Inspect backend logs.',503:'Agent busy. Try again later.'};
      throw new ApiError(response.status, hints[response.status] ?? 'API request failed.', response.headers.get('Retry-After'));
    }
    if (!response.headers.get('Content-Type')?.includes('application/json')) throw new Error('Unexpected response from local API.');
    return await response.json() as T;
  }
  const approvalPath = (thread: string) => {
    if (!isThread(thread)) throw new Error('Enter a valid API approval thread (api- followed by 32 hexadecimal characters).');
    return `/v1/approvals/${encodeURIComponent(thread)}`;
  };
  return {
    health: () => request<{status:string}>('/health'),
    query: (question: string) => request<QueryResult>('/v1/query',{question}),
    metrics: () => request<Metrics>('/v1/metrics'),
    tasks: (status: TaskStatus|'all'='all', after=0) => {
      const params = new URLSearchParams({limit:'20',after_id:String(after)});
      if (status !== 'all') params.set('status',status);
      return request<TaskPage>(`/v1/tasks?${params}`);
    },
    approval: (thread: string) => request<Approval>(approvalPath(thread)),
    decide: (proposal: Approval, approved: boolean) => {
      if (!proposal.pending || !proposal.proposal || !isOperation(proposal.operation_id) || typeof approved !== 'boolean') throw new Error('No valid pending proposal selected.');
      return request<Approval>(`${approvalPath(proposal.thread)}/decision`,{operation_id:proposal.operation_id,approved});
    },
  };
}

/** The API/CLI keep explicit citations for regression checks. Hide only the
 * exact redundant, server-generated reference footer in the chat view.
 * Never strip arbitrary bracketed numbers from answer content. */
export function displayAnswer(result: QueryResult): string {
  const answer = result.answer ?? 'No answer returned.';
  if (result.status !== 'completed' || result.sources.length === 0) return answer;
  if (result.route === 'knowledge') {
    const refs = [...new Set(result.sources.map(s => `[${s.id}]`))].join(' ');
    const footer = `\n\n${refs}`;
    if (answer.endsWith(footer) && answer.slice(0, -footer.length).trim()) {
      return answer.slice(0, -footer.length).trimEnd();
    }
  }
  if (result.route === 'vacation_retrieve' && result.sources.some(s => s.id === 2 && s.title === 'Vacation Policy')) {
    return answer.replace(/(?:Source|Quelle): Vacation Policy \[2\]\. /, '');
  }
  return answer;
}
