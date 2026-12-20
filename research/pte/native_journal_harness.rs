//! AF-PTE-013 native journal qualification harness (not yet compiled).
//! Copy as an example into an independently admitted, disposable SensorGraft
//! checkout. Accepts only the pinned projection; journal paths are private
//! temporary directories generated internally, never supplied by the caller.
use sensorgraft::{backend::GraphBackend,journal::{JournalDatabase,Mutation},model::{Node,Edge}};
use serde_json::{Value,json};
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,BTreeSet},io::Read,path::Path,fs::File};

type R<T> = Result<T,Box<dyn std::error::Error+Send+Sync>>;
const NS:&str="AutoFinetuneEvidence";
const PIN:&str="07ab10d09bbb699a6a483adc631f2428ee91cf0149889d8e9568b62c1f2b596f";
const MAX:usize=65536;
fn ensure(ok:bool,why:&str)->R<()>{
    if !ok{return Err(std::io::Error::other(why).into())} Ok(())
}
fn text<'a>(v:&'a Value,k:&str)->R<&'a str>{
    v[k].as_str().ok_or_else(||std::io::Error::other(format!("missing string {k}")).into())
}
fn sha(b:&[u8])->String{format!("{:x}",Sha256::digest(b))}
fn make_node(id:String,label:&str,body:String)->Node{
    Node{id,labels:BTreeSet::from([label.to_owned()]),
        properties:BTreeMap::from([
            ("projectionSha256".into(),json!(PIN)),
            ("bodyJson".into(),json!(body)),
            ("executionPermission".into(),json!(false))
        ]),embedding:vec![0.]}
}
fn load(path:&Path)->R<(Vec<Node>,Vec<Edge>)>{
    let mut raw=Vec::new();
    File::open(path)?.take((MAX+1) as u64).read_to_end(&mut raw)?;
    ensure(raw.len()<=MAX,"projection bound")?;
    if raw.last()==Some(&b'\n'){raw.pop();}
    ensure(sha(&raw)==PIN,"projection digest mismatch")?;
    let g:Value=serde_json::from_slice(&raw)?;
    ensure(g["schema"]=="af-pte-native-projection-v1" &&
        g["executionPermission"]==false && g["nativeGraphIngestionVerified"]==false,"projection authority")?;
    let rows=g["nodes"].as_array().ok_or_else(||std::io::Error::other("nodes"))?;
    let rels=g["edges"].as_array().ok_or_else(||std::io::Error::other("edges"))?;
    ensure(rows.len()==34 && rels.len()==44,"projection counts")?;
    let mut nodes=Vec::new();let mut edges=Vec::new();let mut ids=BTreeSet::new();
    let root=format!("projection:{PIN}");
    // Preserve the exact original bytes as a string, independently of
    // floating-point parsing/serialization in the structured properties.
    nodes.push(make_node(root.clone(),"EvidenceProjection",String::from_utf8(raw.clone())?));
    ids.insert(root.clone());
    for v in rows{
        let id=text(v,"id")?.to_owned();let kind=text(v,"kind")?;
        ensure(ids.insert(id.clone()),"duplicate node")?;
        ensure(matches!(kind,"ExperimentReceipt"|"AdaptationObservation"|"SelectionReceipt"|"EvaluationReceipt"|"FreshAdaptationCase"),"node label")?;
        ensure(v.get("executionPermission").is_none() || v["executionPermission"]==false,"node authority")?;
        nodes.push(make_node(id,kind,serde_json::to_string(v)?));
    }
    let mut eids=BTreeSet::new();
    for v in rels{
        let from=text(v,"source")?.to_owned();let to=text(v,"target")?.to_owned();
        let kind=text(v,"kind")?.to_owned();
        ensure(ids.contains(&from)&&ids.contains(&to),"edge endpoint")?;
        ensure(matches!(kind.as_str(),"OBSERVED_CASE"|"RECONCILES"|"EVALUATES_SELECTION"|"COMMITS_CASE"|"EVALUATES_CASE"),"edge kind")?;
        let id=format!("edge:{}",sha(&serde_json::to_vec(&(&from,&to,&kind))?));
        ensure(eids.insert(id.clone()),"duplicate relationship")?;
        edges.push(Edge{id,from,to,kind,weight:1.});
    }
    // A manifest node and link to each receipt make exact original projection
    // bytes retrievable without treating a parsed float as the original.
    for n in &nodes[1..]{
        if n.labels.iter().any(|x|matches!(x.as_str(),"ExperimentReceipt"|"SelectionReceipt"|"EvaluationReceipt")){
            let kind="CONTAINS_RECEIPT".to_owned();
            let id=format!("edge:{}",sha(&serde_json::to_vec(&(&root,&n.id,&kind))?));
            ensure(eids.insert(id.clone()),"duplicate manifest edge")?;
            edges.push(Edge{id,from:root.clone(),to:n.id.clone(),kind,weight:1.});
        }
    }
    ensure(nodes.len()==35&&edges.len()==48,"native envelope counts")?;
    Ok((nodes,edges))
}
fn preflight(db:&JournalDatabase,nodes:&[Node],edges:&[Edge])->R<()>{
    ensure(db.state.namespaces.keys().all(|n|n==NS),"unexpected namespace")?;
    if let Some(ns)=db.state.namespaces.get(NS){
        ensure(ns.dimension==1 && ns.representation_id=="ResearchEvidence","namespace identity")?;
        for (id,old) in &ns.nodes{
            ensure(nodes.iter().any(|n|&n.id==id&&n==old),"conflicting node")?;
        }
        for (id,old) in &ns.edges{
            ensure(edges.iter().any(|e|&e.id==id&&e==old),"conflicting edge")?;
        }
    }
    Ok(())
}
fn apply(db:&mut JournalDatabase,nodes:&[Node],edges:&[Edge],limit:usize)->R<()>{
    // Validate all existing content before issuing any mutations. Each
    // journal commit is durable individually; this is not a batch transaction.
    preflight(db,nodes,edges)?;
    if !db.state.namespaces.contains_key(NS){
        db.commit(Mutation::CreateNamespace{name:NS.into(),representation:"ResearchEvidence".into(),dimension:1})?;
    }
    for n in nodes.iter().take(limit){
        if !db.state.namespaces[NS].nodes.contains_key(&n.id){
            db.commit(Mutation::UpsertNode{namespace:NS.into(),node:n.clone()})?;
        }
    }
    if limit>=nodes.len(){
        for e in edges{
            if !db.state.namespaces[NS].edges.contains_key(&e.id){
                db.commit(Mutation::UpsertEdge{namespace:NS.into(),edge:e.clone()})?;
            }
        }
    }
    Ok(())
}
fn verify(db:&JournalDatabase,nodes:&[Node],edges:&[Edge])->R<()>{
    preflight(db,nodes,edges)?;
    let ns=&db.state.namespaces[NS];
    ensure(ns.nodes.len()==nodes.len()&&ns.edges.len()==edges.len(),"readback count")?;
    for n in nodes{ensure(ns.nodes.get(&n.id)==Some(n),"node readback")?;}
    for e in edges{ensure(ns.edges.get(&e.id)==Some(e),"edge readback")?;}
    let hits=db.query(NS,"MATCH (n:FreshAdaptationCase) RETURN n LIMIT 1000",&BTreeMap::new())?;
    let got:BTreeSet<_>=hits.into_iter().map(|h|h.node.id).collect();
    let expected:BTreeSet<_>=nodes.iter().filter(|n|n.labels.contains("FreshAdaptationCase")).map(|n|n.id.clone()).collect();
    ensure(got==expected&&got.len()==12,"fresh-case provenance query")?;
    let root=&ns.nodes[&format!("projection:{PIN}")];
    ensure(sha(root.properties["bodyJson"].as_str().ok_or_else(||std::io::Error::other("root bytes"))?.as_bytes())==PIN,"exact projection bytes")?;
    Ok(())
}
fn main()->R<()>{
    let args:Vec<_>=std::env::args_os().collect();
    ensure(args.len()==2,"usage: native_journal_harness <pinned-projection.json>")?;
    let (nodes,edges)=load(Path::new(&args[1]))?;
    let tmp=tempfile::tempdir()?;
    let path=tmp.path().join("evidence.sgj");
    {
        let mut db=JournalDatabase::open(&path)?;
        apply(&mut db,&nodes,&edges,10)?;
        ensure(db.state.namespaces[NS].nodes.len()==10,"prefix commit")?;
    }
    let revision;
    {
        let mut db=JournalDatabase::open(&path)?;
        apply(&mut db,&nodes,&edges,nodes.len())?;verify(&db,&nodes,&edges)?;
        revision=db.revision();
        apply(&mut db,&nodes,&edges,nodes.len())?;
        ensure(db.revision()==revision,"duplicate mutated journal")?;
    }
    {
        let db=JournalDatabase::open(&path)?;
        verify(&db,&nodes,&edges)?;
        ensure(db.revision()==revision,"restart revision")?;
    }
    // Conflict control in a second private journal. No mutation by apply.
    let cp=tmp.path().join("conflict.sgj");
    let mut db=JournalDatabase::open(&cp)?;
    apply(&mut db,&nodes,&edges,1)?;
    let mut wrong=nodes[0].clone();
    wrong.properties.insert("bodyJson".into(),json!("conflicting bytes"));
    db.commit(Mutation::UpsertNode{namespace:NS.into(),node:wrong})?;
    let before=db.revision();
    ensure(apply(&mut db,&nodes,&edges,nodes.len()).is_err(),"conflict accepted")?;
    ensure(db.revision()==before,"conflict mutated journal")?;
    println!("{}",json!({"schema":"af-pte-native-journal-qualification-v1",
        "projectionSha256":PIN,"nodesVerified":nodes.len(),"edgesVerified":edges.len(),
        "freshCasesQueried":12,"restartVerified":true,"idempotencyVerified":true,
        "conflictRejected":true,"partialResumeVerified":true,"productionDispatchAuthorized":false,
        "executionPermission":false}));
    Ok(())
}
