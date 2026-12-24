"""Thin UI. The authenticated service owns queries, library mutations and review state."""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

PAUSE_SECONDS=3  # in which a load balancer notices that a machine is gone


def render():
    import streamlit as st

    from docmind.ui_parts import answer, notice, passage, question, quote_spans
    base=os.getenv("DOCMIND_API_URL","http://127.0.0.1:8000").rstrip("/")
    def sign_in(problem=None):
        st.session_state.pop("access_key", None)
        st.title("DocMind")
        st.write("Ask a question about your documents and see the passage behind each answer.")
        if problem:
            st.error(problem)
        st.text_input("Personal access key",type="password",key="personal_access_key",width=420)
    token=st.session_state.get("personal_access_key") or st.session_state.get("access_key")
    if not token:
        sign_in()
        return
    def request(method,path,body=None,upload=None,again=True):
        headers={"X-API-Key":token}
        data=None
        if upload is not None:
            boundary=uuid.uuid4().hex
            name=upload.name.replace('"',"_").replace("\r","_").replace("\n","_")
            content=upload.getvalue()
            if len(content)>50*1024*1024: raise ValueError("File exceeds 50 MiB")
            data=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()+content+f'\r\n--{boundary}--\r\n'.encode())
            headers["Content-Type"]="multipart/form-data; boundary="+boundary
        elif body is not None:
            data=json.dumps(body).encode();headers["Content-Type"]="application/json"
        req=urllib.request.Request(base+path,data=data,headers=headers,method=method)
        try:
            with urllib.request.urlopen(req,timeout=180) as response:return json.load(response)
        except urllib.error.HTTPError as exc:
            try: detail=json.load(exc).get("detail","Request rejected")
            except (ValueError,AttributeError): detail="Request rejected"
            wait=exc.headers.get("Retry-After")
            if wait: detail=f"{detail}. Try again in {'a second' if wait=='1' else wait+' seconds'}."
            raise ValueError(str(detail)) from exc
        except OSError as exc:
            # The machine that was working on the answer may be gone, and another one can still give it.
            timed_out=isinstance(getattr(exc,"reason",exc),TimeoutError)
            if again and path=="/query" and not timed_out:
                time.sleep(PAUSE_SECONDS)
                return request(method,path,body,again=False)
            raise ValueError("The document service is unavailable") from exc
    st.session_state.access_key=token
    # Streamlit forgets a field that one run of the page does not show. An outage must not lose the question.
    if "asked" in st.session_state:st.session_state.asked=st.session_state.asked
    try: principal=request("GET","/whoami")
    except ValueError as exc:
        if "X-API-Key" in str(exc): sign_in("That key was not accepted.")
        else:
            # A short outage must not sign anyone out. The button runs the page again.
            st.error(str(exc));st.button("Try again")
        return
    st.sidebar.header("DocMind")
    st.sidebar.caption("Signed in as "+principal["actor_id"])
    if st.sidebar.button("Sign out"):
        for key in ("access_key","personal_access_key"):
            st.session_state.pop(key,None)
        st.rerun()
    if principal.get("generation_mode") == "offline_extractive_demo":
        st.info("Offline workflow demonstration. The extractive reader does not measure generative answer quality.")
    if st.session_state.get("response_actor")!=principal["actor_id"]:
        st.session_state.response_ids = []
        st.session_state.response_actor = principal["actor_id"]
        for key in ("ingestion_job","asked"):st.session_state.pop(key,None)
    roles=principal["roles"]
    try:
        documents=request("GET","/documents")
        for document in documents:
            if document.get("lineage",{}).get("partial_document"):
                st.warning(document["filename"]+": some pages were quarantined; answers cover readable pages only.")
        if "ingestor" in roles:
            uploaded=st.sidebar.file_uploader("Add a document",type=["pdf","docx","txt","md"])
            if uploaded is not None:
                languages = {"Auto-detect": None, "English": "en", "Hindi": "hi"}
                language = st.sidebar.selectbox("Document language", list(languages))
                if st.sidebar.button("Upload document"):
                    path = "/uploads/jobs"
                    if languages[language] is not None:
                        path += "?" + urllib.parse.urlencode(
                            {"expected_language": languages[language]}
                        )
                    job = request("POST", path, upload=uploaded)
                    st.session_state.ingestion_job = job["job_id"]
            if st.session_state.get("ingestion_job") and st.sidebar.button("Check upload status"):
                job=request("GET","/ingest/jobs/"+st.session_state.ingestion_job)
                st.sidebar.write(job["status"])
                error = job.get("error_detail") or {}
                if error.get("message"):
                    st.sidebar.warning(error["message"])
                if error.get("action"):
                    st.sidebar.caption(error["action"])
                if job.get("result"):
                    for item in json.loads(job["result"]).get("files", []):
                        st.sidebar.write(item["filename"] + ": " + item["status"])
                        if item.get("stored_filename") != item["filename"]:
                            st.sidebar.caption("Cached in library as " + item.get("stored_filename", ""))
                        missing=item.get("quality", {}).get("quarantined_pages", [])
                        if missing:st.sidebar.warning("Quarantined pages: " + ", ".join(map(str, missing)))
        if "admin" in roles and documents:
            chosen=st.sidebar.selectbox("Document to remove",documents,format_func=lambda d:d["filename"])
            if st.sidebar.button("Remove document"):
                request("DELETE","/documents/"+chosen["file_id"]);st.rerun()
        options={d["file_id"]:d["filename"] for d in documents}
        if not options:
            st.info("The library is empty. Someone who can add documents needs to upload one first.")
        selected=st.multiselect("Search documents",list(options),format_func=lambda value:options[value],placeholder="All documents")
        with st.form("query",border=False):
            asked=st.text_input("Ask a question",max_chars=2000,key="asked")
            submitted=st.form_submit_button("Ask",type="primary")
        if submitted and asked.strip():
            result=request("POST","/query",{"question":asked,"file_ids":selected or None})
            st.session_state.response_ids.append(result["response_id"])
        for response_id in reversed(st.session_state.get("response_ids",[])):
            try: result=request("GET","/responses/"+response_id)
            except ValueError:
                st.info("This response is no longer available.");continue
            st.divider()
            answer_side,source_side=st.columns(2,gap="large")
            with answer_side:
                # Text from a document or a model goes through st.text or an escaping helper, never through Markdown.
                question(result["question"])
                if result.get("review_status") == "pending":
                    messages = {
                        "query_language_unvalidated":"The question language has not been validated.",
                        "answer_language_unvalidated":"The answer language has not been validated.",
                        "language_policy_unvalidated":"Language support for the selected evidence has not been validated.",
                        "numeric_evidence_conflict":"A number or numeric bound could not be supported by the cited passages.",
                        "incomplete_document_abstention":"Some pages are unreadable, so absence cannot be confirmed.",
                        "strict_human_approval":"This deployment requires human approval.",
                    }
                    reasons = [messages.get(reason, reason.replace("_", " ")) for reason in result.get("review_reasons", [])]
                    st.text(result["answer"])
                    notice(" ".join(["Human review required.",*reasons]))
                else:
                    answer(result["answer"])
                    st.caption(result["review_status"])
                if result.get("release_state") == "draft":
                    st.caption("Unverified absence report. Relevant information may have been missed." if result.get("abstained")
                        else "Unverified draft. Citation found; automated support has not been established.")
                for document in result.get("document_context", {}).get("documents", []):
                    if document.get("quarantined_pages"):
                        st.warning(document["filename"] + ": unreadable pages " + ", ".join(map(str, document["quarantined_pages"])))
                for warning in result.get("warnings", []):
                    st.warning(warning.replace("_", " "))
            with source_side:
                evidence=result.get("evidence", [])
                for source in result["sources"]:
                    text=source.get("content") or source["content_preview"]
                    spans=quote_spans(evidence,source["chunk_id"])
                    with st.expander(source["filename"],expanded=bool(spans)):
                        location="Page "+str(source["page"]) if source.get("page") is not None else str(source.get("section") or "")
                        if location:
                            st.caption(location)
                        st.caption("Retrieved passage" if not source.get("content_truncated") else "Retrieved passage truncated at the response limit")
                        passage(text,spans)
                        if spans:
                            st.caption("The marked words are quoted in the answer. They show where a claim came from. They do not show that it is true.")
            if answer_side.button("Refresh response",key="refresh_"+response_id):st.rerun()
        if "reviewer" in roles:
            st.subheader("Human review")
            for item in request("GET","/review/pending"):
                rid=item["response_id"]
                with st.form("review_"+rid):
                    answer_side,source_side=st.columns(2,gap="large")
                    with answer_side:
                        question(item["question"])
                        answer(item["answer"])
                    with source_side:
                        for source in item["sources"]:
                            passage(source["content"])
                    reasons=item.get("reasons", [])
                    if reasons:st.caption("Review reasons: " + ", ".join(reason.replace("_", " ") for reason in reasons))
                    decision=st.selectbox("Decision",["Choose a decision","approved","edited","rejected"])
                    corrected=st.text_area("Corrected answer")
                    note=st.text_input("Review note")
                    if st.form_submit_button("Save decision"):
                        if decision == "Choose a decision":
                            st.warning("Choose a review decision before saving.")
                            continue
                        request("POST","/review/"+rid,{"decision":decision,"edited_answer":corrected or None,"note":note});st.rerun()
    except ValueError as exc:st.error(str(exc))
