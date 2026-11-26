import {useEffect,useState} from 'react';
import {api,waitForRun} from './api';
import type {RunInfo} from './types';

export function KnowledgeActions({kb,mode,changed}:{kb:string;mode:string;changed:()=>Promise<void>}){
 const [pending,setPending]=useState<string[]>([]),[run,setRun]=useState<RunInfo|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
 async function load(){const state=await api<{pending_document_ids:string[]}>(`/knowledge-bases/${kb}/readiness`);setPending(state.pending_document_ids)}
 useEffect(()=>{if(kb)void load().catch(e=>setError(e.message))},[kb,mode]);
 async function enrich(){setError('');setBusy(true);try{const job=await api<RunInfo>(`/knowledge-bases/${kb}/enrich`,'POST');await waitForRun(job.run_id,setRun);await changed();await load()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}}
 if(!pending.length&&!run&&!error)return null;
 return <div className="knowledge-actions panel"><div><strong>Prepare your knowledge for AI</strong><p>{pending.length} materials need semantic concept extraction and neural indexing. Original files, source IDs and existing citations are preserved.</p>{run&&<p role="status">{run.stage.replaceAll('_',' ')}{run.total_documents?` · ${run.completed_documents||0}/${run.total_documents} documents`:''}</p>}{error&&<p role="alert" className="inline-error">{error}</p>}</div><button className="primary" disabled={busy||mode!=='llm'} onClick={()=>void enrich()}>{busy?'Enriching knowledge…':'Enrich knowledge'}</button></div>
}
