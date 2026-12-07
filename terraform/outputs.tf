output "app_url" {
  description = "Open this in the browser after 5-8 minutes"
  value       = "http://${aws_instance.app.public_ip}:8000"
}

output "public_ip" {
  value = aws_instance.app.public_ip
}

output "ssh_command" {
  value = "ssh -i ${var.project_name}-key.pem ubuntu@${aws_instance.app.public_ip}"
}
