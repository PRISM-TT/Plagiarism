"""Explicit read-only public GitHub URL + immutable SHA intake."""
import hashlib,json,re,urllib.parse,urllib.request,zipfile
from pathlib import Path
from .fingerprints import MAX_FILE

def repository_identity(url,commit):
    p=urllib.parse.urlparse(url)
    if p.scheme!='https' or p.hostname!='github.com' or p.username or p.password or p.port or p.query or p.fragment:
        raise ValueError('repository URL must be plain HTTPS github.com/OWNER/REPO without credentials, query or fragment')
    pieces=p.path.strip('/').split('/')
    if len(pieces)!=2 or any(not re.fullmatch(r'[A-Za-z0-9_.-]+',x) or x in {'.','..'} for x in pieces):raise ValueError('repository URL requires owner and repository name only')
    owner,repo=pieces;repo=repo[:-4] if repo.endswith('.git') else repo
    if not repo or repo in {'.','..'}:raise ValueError('invalid repository name')
    if not isinstance(commit,str) or not re.fullmatch(r'[0-9a-fA-F]{40}',commit):raise ValueError('commit must be the full 40-character hexadecimal SHA, not a branch or abbreviated SHA')
    return owner,repo,commit.lower()

def fetch_public_repository(url,commit,directory):
    owner,repo,commit=repository_identity(url,commit)
    class PublicRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,req,fp,code,msg,headers,newurl):
            p=urllib.parse.urlparse(newurl)
            if p.scheme!='https' or p.hostname not in {'api.github.com','codeload.github.com'} or p.username or p.password or p.port:raise ValueError('unapproved repository download redirect')
            return super().redirect_request(req,fp,code,msg,headers,newurl)
    opener=urllib.request.build_opener(PublicRedirect)
    def request(target):return opener.open(urllib.request.Request(target,headers={'User-Agent':'CHROMA-Guard/1.3','Accept':'application/vnd.github+json'}),timeout=45)
    with request(f'https://api.github.com/repos/{owner}/{repo}/commits/{commit}') as response:
        metadata=response.read(1024*1024+1)
    if len(metadata)>1024*1024:raise ValueError('GitHub commit metadata exceeds size limit')
    obj=json.loads(metadata)
    if not isinstance(obj,dict) or obj.get('sha')!=commit:raise ValueError('GitHub resolved commit does not equal requested SHA')
    archive_url=f'https://codeload.github.com/{owner}/{repo}/zip/{commit}'
    path=Path(directory)/'repository.zip';sha=hashlib.sha256();total=0
    with request(archive_url) as response,path.open('wb') as output:
        if int(response.headers.get('Content-Length','0'))>MAX_FILE:raise ValueError('repository archive exceeds 512 MiB limit')
        while chunk:=response.read(1024*1024):
            total+=len(chunk)
            if total>MAX_FILE:raise ValueError('repository archive exceeds 512 MiB limit')
            sha.update(chunk);output.write(chunk)
    if not zipfile.is_zipfile(path):raise ValueError('GitHub source download is not a ZIP archive')
    return path,{'repository_url':f'https://github.com/{owner}/{repo}','requested_commit':commit,
                 'resolved_commit':obj['sha'],'commit_verified':True,'archive_sha256':sha.hexdigest(),
                 'archive_bytes':total,'acquisition':'explicit_public_github_source_archive','code_executed':False,
                 'limits':'Public GitHub only; rate limits/private repositories may require organizer-captured checkout or ZIP'}
