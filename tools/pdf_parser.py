
import base64
import os
from time import time
from typing import Any, Optional, Dict

import httpx

from config import settings


class PDFParserTool:
    name = "pdf_parser"
    description = """
    A tool to parse PDF files and extract text/table/graph content. Applied for:
    - Read and understand financial reports.
    - Extract financial data from tables and graphs.
    - Obtain insights and key information from the reports"""


    def __init__(self):
        self.api_key = settings.DASHSCOPE_API_KEY
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/docmind/document-analysis"
    
    def _submit_task(self, file_path: str) -> Optional[str]:
        with open(file_path, 'rb') as f:
            file_content = base64.standard_b64encode(f.read()).decode('utf-8')
        
        file_name = os.path.basename(file_path)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "docmind-v1",
            "input": {
                "file_type": "pdf",
                "file_name": file_name,
                "file_content": file_content
            },
            "parameters": {
                "parse_mode": "scan",  # scan模式更适合复杂文档
                "output_figure": True,
                "output_table": True
            }
        }
        
        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.base_url}/async-submit",
                    headers=headers,
                    json=payload
                )

                if response.status_code == 200:
                    result = response.json()
                    if result.get("output", {}).get("task_id"):
                        return result["output"]["task_id"]
                    else:
                        print("Task submission failed: No task_id in response.")
                        return None
                else:
                    print(f"API request failed with status code {response.status_code}: {response.text}")
                    return None
        except Exception as e:
            print(f"Exception during API request: {e}")
            return None
    def _get_task_result(self, task_id: str, max_wait: int = 120) -> Optional[Dict]:

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "task_id": task_id
        }
        
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            try:
                with httpx.Client(timeout=30.0) as client:
                    response = client.post(
                        f"{self.base_url}/async-fetch",
                        headers=headers,
                        json=payload
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        task_status = result.get("output", {}).get("task_status")
                        
                        if task_status == "SUCCEEDED":
                            return result.get("output", {}).get("result")
                        elif task_status == "FAILED":
                            print(f"Task failed: {result}")
                            return None
                        else:
                            # 任务还在处理中
                            time.sleep(2)
                    else:
                        print(f"failed getting result: {response.status_code}")
                        return None
            except Exception as e:
                print(f"Exception occurred while getting result: {e}")
                time.sleep(2)
        
        print("Task timeout")
        return None
    

    def _parse_result(self, result: Dict) -> Dict[str, Any]:
        
        parsed = {
            "text_content": "",
            "tables": [],
            "figures": [],
            "page_count": 0,
            "sections": []
        }
        
        if not result:
            return parsed
        
        pages = result.get("pages", [])
        parsed["page_count"] = len(pages)
        
        all_text = []
        for page in pages:
            page_text = []
            for block in page.get("blocks", []):
                if block.get("type") == "text":
                    text = block.get("text", "")
                    if text:
                        page_text.append(text)
                elif block.get("type") == "table":
                    parsed["tables"].append({
                        "page": page.get("page_no", 0),
                        "content": block.get("table", {})
                    })
                elif block.get("type") == "figure":
                    parsed["figures"].append({
                        "page": page.get("page_no", 0),
                        "caption": block.get("caption", "")
                    })
            
            all_text.append("\n".join(page_text))
        
        parsed["text_content"] = "\n\n--- Page Break---\n\n".join(all_text)        
        return parsed
    
    def parse_local_pdf(self, file_path: str) -> Dict[str, Any]:
        
        try:
            from PyPDF2 import PdfReader
            
            reader = PdfReader(file_path)
            
            result = {
                "success": True,
                "file_path": file_path,
                "page_count": len(reader.pages),
                "text_content": "",
                "pages": []
            }
            
            all_text = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                all_text.append(text)
                result["pages"].append({
                    "page_no": i + 1,
                    "text": text[:2000] if len(text) > 2000 else text
                })
            
            result["text_content"] = "\n\n".join(all_text)
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "file_path": file_path
            }
    
    def run(self, file_path: str, use_docmind: bool = True) -> Dict[str, Any]:
        
        if not os.path.exists(file_path):
            return {
                "success": False,
                "error": f"File not found: {file_path}"
            }

        if use_docmind and self.api_key:
            print(f"Use DocMind API: {file_path}")
            task_id = self._submit_task(file_path)
            if task_id:
                result = self._get_task_result(task_id)
                if result:
                    parsed = self._parse_result(result)
                    parsed["success"] = True
                    parsed["method"] = "docmind"
                    return parsed
            print("DocMind failed, fallback to local parsing.")
        elif use_docmind and not self.api_key:
            print("DASHSCOPE_API_KEY not set, skipping DocMind API and using local parsing.")

        
        result = self.parse_local_pdf(file_path)
        result["method"] = "local"
        return result

PDF_PARSER_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "pdf_parser",
        "description": "A tool to parse PDF files and extract text/table/graph content. Applied for:\n- Read and understand financial reports.\n- Extract financial data from tables and graphs.\n- Obtain insights and key information from the reports",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The full path to the PDF file"
                },
                "use_docmind": {
                    "type": "boolean",
                    "description": "Whether to use the DocMind API for advanced parsing, default is True (requires DASHSCOPE_API_KEY)",
                    "default": True
                }
            },
            "required": ["file_path"]
        }
    }
}


if __name__ == "__main__":
    # 测试
    parser = PDFParserTool()
    
    test_path = ""
    
    if os.path.exists(test_path):
        print(f"resolving file: {test_path}")
        result = parser.run(test_path)
        print(f"success: {result.get('success')}")
        print(f"page count: {result.get('page_count')}")
        print(f"text length: {len(result.get('text_content', ''))}")
        print(f"first 500 characters:\n{result.get('text_content', '')[:500]}")
    else:
        print(f"test file not found: {test_path}")
