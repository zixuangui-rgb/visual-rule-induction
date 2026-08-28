# 示例说明

真实、可审计的 catalog 示例就是 `data/public/aligned_samples.jsonl` 的任意一行；这里
不再维护一份使用占位符的伪 schema，以免它与真实接口漂移。

请注意：catalog 整行不是模型输入。panel builder 每次只提取一个
`row["paths"][path_id]["payload"]`，再转换成该模态真正需要的 messages。direct RGB
中的 `frame_id`、`image_path` 和 `png_sha256` 也只是 runner 定位与核验资产所用，不能
作为文字发给模型。

`response.example.json` 只展示统一响应 envelope 的字段，不属于冻结 panel，不能拿去
正式评分。sample/root/path 身份只保存在 panel 的私有 request index 中，不要求模型
runner 重复写入响应。

`truncated` 的机器定义是 `output_tokens >= config 中的 max_new_tokens`，而不是由执行者
主观判断；两者不一致时正式 scorer 会拒绝运行。

`input_tokens` 和 `latency_seconds` 允许为 null，表示后端确实无法提供该描述性成本信息；
`output_tokens` 与 `image_count` 不能省略或置空。
