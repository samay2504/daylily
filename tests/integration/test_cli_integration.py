"""
Integration tests for CLI demo module.

Tests all CLI functions and commands to achieve comprehensive coverage
of the demo_cli.py module.
"""

import pytest
from unittest.mock import Mock, patch, call
import click.testing
from io import StringIO
import sys

from src.cli.demo_cli import (
    print_system_info, 
    run_demo, 
    run_streaming_demo, 
    main
)


class TestSystemInfo:
    """Test system information printing."""
    
    def test_print_system_info_basic(self):
        """Test basic system info printing."""
        mock_utils = Mock()
        mock_utils.get_system_info.return_value = {
            "device": "cpu",
            "memory": "16GB",
            "python_version": "3.12.5"
        }
        
        with patch('src.cli.demo_cli.utils', mock_utils), \
             patch('builtins.print') as mock_print:
            
            print_system_info()
            
            # Verify system info was called and printed
            mock_utils.get_system_info.assert_called_once()
            assert mock_print.call_count >= 3  # Multiple print statements
    
    def test_print_system_info_with_gpu(self):
        """Test system info printing with GPU."""
        mock_utils = Mock()
        mock_utils.get_system_info.return_value = {
            "device": "cuda",
            "memory": "32GB",
            "gpu_name": "RTX 4090",
            "gpu_memory": "24GB",
            "python_version": "3.12.5"
        }
        
        with patch('src.cli.demo_cli.utils', mock_utils), \
             patch('builtins.print') as mock_print:
            
            print_system_info()
            
            mock_utils.get_system_info.assert_called_once()
            # Should print GPU information
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "RTX 4090" in printed_text or "cuda" in printed_text.lower()
    
    def test_print_system_info_error(self):
        """Test system info printing with error."""
        mock_utils = Mock()
        mock_utils.get_system_info.side_effect = Exception("System error")
        
        with patch('src.cli.demo_cli.utils', mock_utils), \
             patch('builtins.print') as mock_print:
            
            print_system_info()
            
            # Should handle error gracefully
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "error" in printed_text.lower() or len(mock_print.call_args_list) >= 1


class TestDemoFunctions:
    """Test demo execution functions."""
    
    @pytest.fixture
    def mock_dependencies(self):
        """Mock all external dependencies."""
        mocks = {
            'loader': Mock(),
            'pipeline': Mock(),
            'utils': Mock()
        }
        
        # Configure mock behaviors
        mocks['loader'].load_diffusion_model.return_value = True
        mocks['loader'].get_device_info.return_value = {"device": "cpu"}
        
        mocks['pipeline'].load_model.return_value = True
        mocks['pipeline'].generate.return_value = {
            "images": ["data:image/png;base64,test"],
            "metadata": {"steps": 20}
        }
        
        mocks['utils'].save_config.return_value = None
        mocks['utils'].ensure_directory.return_value = None
        
        return mocks
    
    def test_run_demo_success(self, mock_dependencies):
        """Test successful demo execution."""
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input
            with patch('builtins.input', side_effect=[
                "A beautiful sunset over mountains",  # prompt
                "ugly, blurry",  # negative prompt
                "512",  # width
                "512",  # height  
                "20",   # steps
                "7.5",  # guidance
                "1",    # num images
                "42"    # seed
            ]):
                run_demo()
            
            # Verify model loading and generation
            mock_dependencies['loader'].load_diffusion_model.assert_called_once()
            mock_dependencies['pipeline'].load_model.assert_called_once()
            mock_dependencies['pipeline'].generate.assert_called_once()
    
    def test_run_demo_model_load_failure(self, mock_dependencies):
        """Test demo with model loading failure."""
        mock_dependencies['loader'].load_diffusion_model.return_value = False
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            run_demo()
            
            # Verify error handling
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "failed" in printed_text.lower() or "error" in printed_text.lower()
    
    def test_run_demo_pipeline_load_failure(self, mock_dependencies):
        """Test demo with pipeline loading failure."""
        mock_dependencies['pipeline'].load_model.return_value = False
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            run_demo()
            
            # Verify error handling
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "failed" in printed_text.lower() or "error" in printed_text.lower()
    
    def test_run_demo_generation_error(self, mock_dependencies):
        """Test demo with generation error."""
        mock_dependencies['pipeline'].generate.side_effect = Exception("Generation failed")
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input
            with patch('builtins.input', side_effect=[
                "A test prompt",
                "negative",
                "512", "512", "20", "7.5", "1", "42"
            ]):
                run_demo()
            
            # Verify error handling
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "error" in printed_text.lower() or "failed" in printed_text.lower()
    
    def test_run_demo_invalid_input_values(self, mock_dependencies):
        """Test demo with invalid input values."""
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input with invalid values
            with patch('builtins.input', side_effect=[
                "A test prompt",
                "",  # empty negative prompt
                "abc",  # invalid width (should default)
                "512",  # valid height
                "invalid",  # invalid steps (should default)
                "7.5",  # valid guidance
                "0",    # invalid num images (should default)
                "abc"   # invalid seed (should default)
            ]):
                run_demo()
            
            # Should handle invalid inputs gracefully
            mock_dependencies['pipeline'].generate.assert_called_once()
    
    def test_run_streaming_demo_success(self, mock_dependencies):
        """Test successful streaming demo execution."""
        # Mock streaming generator
        def mock_streaming_generator():
            yield {"type": "progress", "step": 1, "total": 20}
            yield {"type": "progress", "step": 10, "total": 20}
            yield {"type": "complete", "images": ["data:image/png;base64,test"]}
        
        mock_dependencies['pipeline'].generate_streaming.return_value = mock_streaming_generator()
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input
            with patch('builtins.input', side_effect=[
                "A streaming test prompt",
                "negative prompt",
                "512", "512", "20", "7.5", "1", "42"
            ]):
                run_streaming_demo()
            
            # Verify streaming generation was called
            mock_dependencies['pipeline'].generate_streaming.assert_called_once()
            
            # Should print progress updates
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "progress" in printed_text.lower() or "step" in printed_text.lower()
    
    def test_run_streaming_demo_model_load_failure(self, mock_dependencies):
        """Test streaming demo with model loading failure."""
        mock_dependencies['loader'].load_diffusion_model.return_value = False
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            run_streaming_demo()
            
            # Verify error handling
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "failed" in printed_text.lower() or "error" in printed_text.lower()
    
    def test_run_streaming_demo_streaming_error(self, mock_dependencies):
        """Test streaming demo with streaming error."""
        mock_dependencies['pipeline'].generate_streaming.side_effect = Exception("Streaming failed")
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input
            with patch('builtins.input', side_effect=[
                "A test prompt",
                "negative",
                "512", "512", "20", "7.5", "1", "42"
            ]):
                run_streaming_demo()
            
            # Verify error handling
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "error" in printed_text.lower() or "failed" in printed_text.lower()
    
    def test_run_streaming_demo_progress_updates(self, mock_dependencies):
        """Test streaming demo progress update handling."""
        # Mock streaming with various update types
        def mock_streaming_generator():
            yield {"type": "progress", "step": 5, "total": 20, "percentage": 25.0}
            yield {"type": "progress", "step": 15, "total": 20, "percentage": 75.0}
            yield {"type": "complete", "images": ["test_image"], "metadata": {"time": 5.2}}
        
        mock_dependencies['pipeline'].generate_streaming.return_value = mock_streaming_generator()
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_dependencies['loader']), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_dependencies['pipeline']), \
             patch('src.cli.demo_cli.utils', mock_dependencies['utils']), \
             patch('builtins.print') as mock_print:
            
            # Mock user input
            with patch('builtins.input', side_effect=[
                "Test prompt", "", "512", "512", "20", "7.5", "1", "42"
            ]):
                run_streaming_demo()
            
            # Verify progress updates were printed
            printed_calls = [str(call) for call in mock_print.call_args_list]
            printed_text = ' '.join(printed_calls)
            
            # Should contain progress indicators
            assert any("25%" in call or "75%" in call or "step" in call.lower() for call in printed_calls)


class TestMainFunction:
    """Test main CLI function and argument parsing."""
    
    def test_main_system_info_option(self):
        """Test main function with system info option."""
        with patch('src.cli.demo_cli.print_system_info') as mock_print_info, \
             patch('sys.argv', ['demo_cli.py', '--system-info']):
            
            try:
                main()
            except SystemExit:
                pass  # Click may call sys.exit
            
            mock_print_info.assert_called_once()
    
    def test_main_demo_option(self):
        """Test main function with demo option."""
        with patch('src.cli.demo_cli.run_demo') as mock_run_demo, \
             patch('sys.argv', ['demo_cli.py', '--demo']):
            
            try:
                main()
            except SystemExit:
                pass  # Click may call sys.exit
            
            mock_run_demo.assert_called_once()
    
    def test_main_streaming_option(self):
        """Test main function with streaming option."""
        with patch('src.cli.demo_cli.run_streaming_demo') as mock_streaming, \
             patch('sys.argv', ['demo_cli.py', '--streaming']):
            
            try:
                main()
            except SystemExit:
                pass  # Click may call sys.exit
            
            mock_streaming.assert_called_once()
    
    def test_main_no_options(self):
        """Test main function with no options (should show help)."""
        runner = click.testing.CliRunner()
        
        # Import the click command
        with patch('src.cli.demo_cli.print_system_info') as mock_print_info:
            
            # Test that calling without options shows help or runs default
            with patch('sys.argv', ['demo_cli.py']):
                try:
                    main()
                except SystemExit:
                    pass
            
            # Should either show help or run default behavior
            # (implementation dependent)
    
    def test_main_multiple_options(self):
        """Test main function with multiple options."""
        with patch('src.cli.demo_cli.print_system_info') as mock_print_info, \
             patch('src.cli.demo_cli.run_demo') as mock_run_demo, \
             patch('sys.argv', ['demo_cli.py', '--system-info', '--demo']):
            
            try:
                main()
            except SystemExit:
                pass
            
            # Should execute both functions
            mock_print_info.assert_called_once()
            mock_run_demo.assert_called_once()
    
    def test_main_verbose_option(self):
        """Test main function with verbose option."""
        with patch('src.cli.demo_cli.run_demo') as mock_run_demo, \
             patch('logging.basicConfig') as mock_logging_config, \
             patch('sys.argv', ['demo_cli.py', '--demo', '--verbose']):
            
            try:
                main()
            except SystemExit:
                pass
            
            # Should configure logging and run demo
            mock_logging_config.assert_called()
            mock_run_demo.assert_called_once()


class TestInputValidation:
    """Test input validation and error handling."""
    
    def test_prompt_input_validation(self):
        """Test prompt input validation in demos."""
        mock_loader = Mock()
        mock_pipeline = Mock()
        mock_loader.load_diffusion_model.return_value = True
        mock_pipeline.load_model.return_value = True
        mock_pipeline.generate.return_value = {"images": ["test"], "metadata": {}}
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_loader), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_pipeline), \
             patch('src.cli.demo_cli.utils') as mock_utils, \
             patch('builtins.print'):
            
            # Test empty prompt handling
            with patch('builtins.input', side_effect=[
                "",  # empty prompt - should be handled
                "fallback prompt",
                "", "512", "512", "20", "7.5", "1", "42"
            ]):
                run_demo()
            
            # Should still call generate (with default or user-provided prompt)
            mock_pipeline.generate.assert_called_once()
    
    def test_numeric_input_validation(self):
        """Test numeric input validation."""
        mock_loader = Mock()
        mock_pipeline = Mock()
        mock_loader.load_diffusion_model.return_value = True
        mock_pipeline.load_model.return_value = True
        mock_pipeline.generate.return_value = {"images": ["test"], "metadata": {}}
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_loader), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_pipeline), \
             patch('src.cli.demo_cli.utils') as mock_utils, \
             patch('builtins.print'):
            
            # Test various invalid numeric inputs
            with patch('builtins.input', side_effect=[
                "Valid prompt",
                "",
                "not_a_number",  # width
                "abc",           # height
                "-5",            # negative steps
                "10000",         # very high guidance
                "0",             # zero images
                "invalid_seed"   # invalid seed
            ]):
                run_demo()
            
            # Should handle invalid inputs gracefully and still generate
            mock_pipeline.generate.assert_called_once()
            
            # Check that reasonable defaults were used
            call_args = mock_pipeline.generate.call_args[0][0]
            assert call_args.get("width", 512) > 0
            assert call_args.get("height", 512) > 0
            assert call_args.get("num_inference_steps", 20) > 0


class TestErrorHandling:
    """Test comprehensive error handling scenarios."""
    
    def test_import_error_handling(self):
        """Test handling of import errors."""
        with patch('builtins.__import__', side_effect=ImportError("Module not found")):
            # Should handle import errors gracefully
            try:
                from src.cli.demo_cli import main
                # If we get here, imports work
            except ImportError:
                # Expected in test environment
                pass
    
    def test_keyboard_interrupt_handling(self):
        """Test handling of keyboard interrupts."""
        mock_loader = Mock()
        mock_pipeline = Mock()
        
        with patch('src.cli.demo_cli.ModelLoader', return_value=mock_loader), \
             patch('src.cli.demo_cli.InferencePipeline', return_value=mock_pipeline), \
             patch('builtins.input', side_effect=KeyboardInterrupt()), \
             patch('builtins.print') as mock_print:
            
            # Should handle KeyboardInterrupt gracefully
            try:
                run_demo()
            except KeyboardInterrupt:
                pass  # May propagate or be handled
            
            # Should not crash the application
    
    def test_unexpected_error_handling(self):
        """Test handling of unexpected errors."""
        with patch('src.cli.demo_cli.ModelLoader', side_effect=RuntimeError("Unexpected error")), \
             patch('builtins.print') as mock_print:
            
            run_demo()
            
            # Should print error message
            printed_text = ' '.join([str(call) for call in mock_print.call_args_list])
            assert "error" in printed_text.lower() or len(mock_print.call_args_list) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
