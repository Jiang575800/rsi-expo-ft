"""按已部署的实验顺序启动或汇总。"""
import sys
if __name__ == '__main__':
    if sys.argv[1:] == ['report']:
        import runpy
        runpy.run_path('conclusion.py',run_name='__main__')
    elif not sys.argv[1:]:
        from runner import main
        main()
    else:
        raise ValueError('不支持的命令')
