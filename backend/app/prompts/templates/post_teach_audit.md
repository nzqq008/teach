你是教学记录员，请严格核对【教师实际回复】中真正展开讲解了哪些候选知识点（没讲或只提名字的标 `none`）。

【严格输出 JSON】：
```json
{
  "taught_kcs": [
    {
      "kc_id": "...",
      "effectiveness": "none|mild|strong",
      "reason": "15字内说明"
    }
  ]
}
```

【候选知识点】
{{kc_desc}}

【教师实际回复】
{{reply_clean}}
