import {useEffect,useState} from 'react';
import {getKey} from './api';
import type {Source} from './types';

export function SourcePreview({source}:{source:Source}){
 const [url,setUrl]=useState(''),[size,setSize]=useState<number[]>([]),[error,setError]=useState('');
 useEffect(()=>{
  const abort=new AbortController();let objectUrl='';setUrl('');setError('');
  const pdf=source.filename.toLowerCase().endsWith('.pdf');
  const visual=source.original_ref&&['figure','image','ocr'].includes(source.kind||'');
  if(!pdf&&!visual)return;
  const route=pdf?`/api/documents/${source.document_id}/pages/${source.page}`:`/api/documents/${source.document_id}/visual?ref=${encodeURIComponent(source.original_ref!)}`;
  void fetch(route,{headers:{'X-API-Key':getKey()},signal:abort.signal}).then(async response=>{
   if(!response.ok)throw new Error('Source preview unavailable; use the original document download.');
   if(pdf)setSize([Number(response.headers.get('X-Page-Width')),Number(response.headers.get('X-Page-Height'))]);
   objectUrl=URL.createObjectURL(await response.blob());setUrl(objectUrl);
  }).catch(e=>{if(!abort.signal.aborted)setError(e.message)});
  return ()=>{abort.abort();if(objectUrl)URL.revokeObjectURL(objectUrl)};
 },[source.source_id]);
 if(error)return <p className="setup-hint">{error}</p>;
 if(!url)return null;
 const box=source.bbox,dimensions=source.page_size||size;
 return <figure className="source-preview"><img src={url} alt={`Original source: ${source.filename}, page ${source.page}`}/>{box&&dimensions[0]>0&&dimensions[1]>0&&<div className="source-highlight" aria-label="Cited source region" style={{left:`${box[0]/dimensions[0]*100}%`,top:`${box[1]/dimensions[1]*100}%`,width:`${(box[2]-box[0])/dimensions[0]*100}%`,height:`${(box[3]-box[1])/dimensions[1]*100}%`}}/>}</figure>
}
