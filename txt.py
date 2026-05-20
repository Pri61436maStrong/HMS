import os
import sys

# 增加递归深度限制（兜底，避免极端情况）
sys.setrecursionlimit(10000)

def main():
    # 1. 配置参数（可根据需要调整）
    root_dir = os.getcwd()  # 目标根文件夹（当前工作目录）
    current_script = os.path.abspath(__file__)  # 当前脚本路径（避免复制自身）
    exclude_folders = ["__pycache__", ".git", "venv", ".venv", "node_modules", "dist", "build"]  # 要排除的文件夹
    target_ext = ".py"  # 要收集的文件类型
    summary_filename = "code_summary.py"  # 汇总文件名称
    
    # 获取当前脚本的文件名（用于额外排除）
    current_script_name = os.path.basename(current_script)

    # 2. 收集所有符合条件的代码文件（排除自身和缓存文件夹）
    file_list = []
    print(f"正在扫描目录: {root_dir}")
    print(f"当前脚本路径: {current_script}")
    print(f"当前脚本文件名: {current_script_name}")
    
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # 排除不需要的文件夹（直接修改dirnames，os.walk会跳过这些文件夹）
        dirnames[:] = [d for d in dirnames if d not in exclude_folders]
        
        for filename in filenames:
            if filename.endswith(target_ext):
                file_path = os.path.abspath(os.path.join(dirpath, filename))
                
                # 多重排除条件：确保当前脚本绝对不会被包含
                skip = False
                
                # 条件1：排除当前脚本文件（通过完整路径比较）
                if file_path == current_script:
                    print(f"跳过当前脚本（完整路径匹配）: {filename}")
                    skip = True
                
                # 条件2：排除与当前脚本同名的文件（额外安全措施）
                if filename == current_script_name:
                    print(f"跳过与当前脚本同名的文件: {filename}")
                    skip = True
                
                # 条件3：排除汇总文件
                if filename == summary_filename:
                    print(f"跳过汇总文件: {filename}")
                    skip = True
                
                if skip:
                    continue
                
                # 记录文件的相对路径（统一用/分隔，方便查看归属）
                relative_path = os.path.relpath(file_path, root_dir).replace(os.sep, "/")
                file_list.append(relative_path)

    print(f"\n找到 {len(file_list)} 个符合条件的代码文件")

    # 3. 生成代码总架构（目录树）- 使用更简单的方法
    def generate_directory_tree(file_paths):
        if not file_paths:
            return "无有效代码文件"
        
        # 构建树形结构
        tree = {}
        
        # 将文件路径分解并构建树
        for path in sorted(file_paths):
            parts = path.split("/")
            current = tree
            
            # 处理目录部分
            for part in parts[:-1]:  # 排除最后一个部分（文件名）
                if part not in current:
                    current[part] = {}
                current = current[part]
            
            # 添加文件
            filename = parts[-1]
            if "__files__" not in current:
                current["__files__"] = []
            current["__files__"].append(filename)
        
        # 生成目录树字符串
        def build_tree_str(node, indent=0, is_last=True, prefix=""):
            lines = []
            
            # 获取当前节点的子节点（排除__files__特殊键）
            folders = [k for k in node.keys() if k != "__files__"]
            folders.sort()
            
            # 添加文件夹
            for i, folder in enumerate(folders):
                is_last_folder = (i == len(folders) - 1) and ("__files__" not in node or not node["__files__"])
                connector = "└── " if is_last_folder else "├── "
                
                lines.append(f"{prefix}{connector}📁 {folder}")
                
                # 下一级前缀
                next_prefix = prefix + ("    " if is_last_folder else "│   ")
                lines.extend(build_tree_str(node[folder], indent + 1, is_last_folder, next_prefix))
            
            # 添加文件
            if "__files__" in node:
                files = sorted(node["__files__"])
                for i, file in enumerate(files):
                    is_last_file = (i == len(files) - 1)
                    connector = "└── " if is_last_file else "├── "
                    lines.append(f"{prefix}{connector}📄 {file}")
            
            return lines
        
        # 构建完整的目录树
        tree_lines = ["📦 项目结构"]
        tree_lines.extend(build_tree_str(tree))
        return "\n".join(tree_lines)

    # 生成总架构字符串
    total_architecture = generate_directory_tree(file_list)

    # 4. 写入汇总文件
    with open(summary_filename, "w", encoding="utf-8") as summary_file:
        # 写入总架构
        summary_file.write("# ========== 代码总架构 ==========\n")
        summary_file.write("# 生成时间: " + sys.argv[0] + "\n")
        summary_file.write("# 排除的文件夹: " + ", ".join(exclude_folders) + "\n")
        summary_file.write("# 目标文件类型: " + target_ext + "\n")
        summary_file.write("# ================================\n\n")
        summary_file.write(total_architecture)
        summary_file.write("\n\n" + "="*80 + "\n\n")

        # 逐个写入代码文件内容（标注归属）
        for i, relative_path in enumerate(file_list):
            full_path = os.path.join(root_dir, relative_path)
            
            # 添加分隔线和文件信息
            summary_file.write(f"# {'='*78}\n")
            summary_file.write(f"# 文件 {i+1}/{len(file_list)}: {relative_path}\n")
            summary_file.write(f"# {'='*78}\n\n")
            
            # 尝试以多种编码读取文件
            try:
                # 尝试utf-8
                try:
                    with open(full_path, "r", encoding="utf-8") as code_file:
                        code_content = code_file.read()
                except UnicodeDecodeError:
                    # 尝试gbk
                    try:
                        with open(full_path, "r", encoding="gbk") as code_file:
                            code_content = code_file.read()
                    except UnicodeDecodeError:
                        # 尝试latin-1
                        with open(full_path, "r", encoding="latin-1") as code_file:
                            code_content = code_file.read()
                
                summary_file.write(code_content)
                
                # 确保每个文件后有一个空行（除非是最后一个文件）
                if i < len(file_list) - 1:
                    summary_file.write("\n\n")
            except Exception as e:
                summary_file.write(f"# 读取文件失败：{str(e)}\n\n")

    print(f"\n汇总完成！共收集 {len(file_list)} 个代码文件，结果已保存到：{summary_filename}")
    
    # 打印一些统计信息
    print("\n📊 统计信息:")
    print(f"  - 总文件数: {len(file_list)}")
    print(f"  - 排除文件夹: {', '.join(exclude_folders)}")
    print(f"  - 目标扩展名: {target_ext}")
    print(f"  - 当前脚本已排除: {current_script_name}")
    print(f"  - 汇总文件已排除: {summary_filename}")
    
    # 显示目录树预览
    print("\n🌳 目录树预览:")
    if total_architecture:
        lines = total_architecture.split('\n')
        for line in lines[:20]:  # 只显示前20行
            print(line)
        if len(lines) > 20:
            print("... (已截断，完整结构请查看汇总文件)")
    else:
        print("无代码文件")

if __name__ == "__main__":
    main()