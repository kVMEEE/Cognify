import type {RunInfo,Result} from './types';
export function getKey() {return sessionStorage.getItem('cognify-key') || 'local-development-key'}
export async function api<T>(path: string, method='GET', body?: unknown): Promise<T> {
  const form = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {method, headers: {'X-API-Key': getKey(), ...(!form && body ? {'Content-Type': 'application/json'} : {})}, body: body ? (form ? body : JSON.stringify(body)) : undefined});
  } catch {
    throw new Error('Cannot reach Cognify. Start both services with npm run dev from the Cognify folder.');
  }
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const detail = typeof error.detail === 'string' ? error.detail : Array.isArray(error.detail) ? error.detail.map((item: {msg?:string}) => item.msg || 'Invalid input').join('; ') : response.status >= 500 ? 'The backend server is unavailable. Run npm run dev from the Cognify folder to start both services.' : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}
export function download(data: unknown, name: string) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type:'application/json'}));
  const a = document.createElement('a'); a.href=url; a.download=name; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}
export async function original(id: string, name: string) {
  const response = await fetch(`/api/documents/${id}/original`, {headers:{'X-API-Key':getKey()}});
  if (!response.ok) throw new Error('Original document unavailable');
  const url=URL.createObjectURL(await response.blob()); const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}

export class RunFailure extends Error {
  run:RunInfo;
  constructor(run:RunInfo){super(run.error||run.result?.answer||'This workflow could not complete.');this.run=run}
}

export async function waitForRun(id:string,progress:(run:RunInfo)=>void):Promise<Result>{
  localStorage.setItem('cognify-active-run',id);
  while(true){
    const run=await api<RunInfo>(`/runs/${id}`);progress(run);
    if(run.status==='completed'){localStorage.removeItem('cognify-active-run');return run.result!}
    if(['failed','interrupted'].includes(run.status))throw new RunFailure(run);
    await new Promise(resolve=>setTimeout(resolve,1000));
  }
}
