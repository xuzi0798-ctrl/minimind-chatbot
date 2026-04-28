import os
import time
import json

# 测试不同模型的推理速度
def test_inference_speed():
    try:
        from llama_cpp import Llama
    except ImportError:
        print("llama-cpp-python 未安装，跳过模型测试")
        return
    
    # 测试文本
    test_prompts = [
        "什么是大语言模型？",
        "什么是RAG技术？",
        "什么是模型量化？"
    ]
    
    # 测试不同量化模型
    quantized_models = [
        ("q4_0", os.path.join("quantization", "minimind_q4_0.gguf")),
        ("q8_0", os.path.join("quantization", "minimind_q8_0.gguf"))
    ]
    
    results = {}
    
    for model_name, model_path in quantized_models:
        if not os.path.exists(model_path):
            print(f"模型文件不存在: {model_path}")
            results[model_name] = "模型文件不存在"
            continue
        
        print(f"测试模型: {model_name}")
        
        try:
            # 加载模型
            llm = Llama(
                model_path=model_path,
                n_ctx=2048,
                n_threads=4
            )
            
            model_results = []
            total_time = 0
            total_tokens = 0
            
            for prompt in test_prompts:
                start_time = time.time()
                
                # 生成回答
                output = llm(prompt, max_tokens=100)
                
                end_time = time.time()
                inference_time = end_time - start_time
                response = output["choices"][0]["text"].strip()
                tokens_generated = len(response.split())
                
                total_time += inference_time
                total_tokens += tokens_generated
                
                model_results.append({
                    "prompt": prompt,
                    "response": response,
                    "inference_time": inference_time,
                    "tokens_generated": tokens_generated
                })
                
                print(f"问题: {prompt}")
                print(f"回答: {response[:50]}...")
                print(f"推理时间: {inference_time:.2f}秒")
                print(f"生成词数: {tokens_generated}")
                print("=" * 50)
            
            avg_time_per_token = total_time / total_tokens if total_tokens > 0 else 0
            results[model_name] = {
                "tests": model_results,
                "average_time_per_token": avg_time_per_token
            }
            
            print(f"平均每词推理时间: {avg_time_per_token:.4f}秒")
            print("=" * 50)
            
        except Exception as e:
            print(f"测试失败: {e}")
            results[model_name] = f"测试失败: {e}"
    
    # 保存测试结果
    output_path = os.path.join("logs", "performance_test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"测试结果已保存到: {output_path}")
    return results

# 测试RAG功能
def test_rag_functionality():
    try:
        from rag.simple_rag import retrieve_relevant_docs
    except ImportError:
        print("RAG模块未找到，跳过RAG测试")
        return
    
    # 测试查询
    test_queries = [
        "什么是RAG技术？",
        "什么是大语言模型？",
        "模型量化有什么作用？"
    ]
    
    results = {}
    
    for query in test_queries:
        print(f"RAG检索测试: {query}")
        retrieved_docs = retrieve_relevant_docs(query)
        
        results[query] = {
            "retrieved_docs_count": len(retrieved_docs),
            "retrieved_docs": retrieved_docs
        }
        
        print(f"检索到 {len(retrieved_docs)} 个相关文档")
        for i, doc in enumerate(retrieved_docs):
            print(f"{i+1}. {doc[:100]}...")
        print("=" * 50)
    
    # 保存测试结果
    output_path = os.path.join("logs", "rag_test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"RAG测试结果已保存到: {output_path}")
    return results

if __name__ == "__main__":
    print("开始性能测试...")
    test_inference_speed()
    print("\n开始RAG功能测试...")
    test_rag_functionality()
